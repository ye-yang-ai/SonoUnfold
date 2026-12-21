"""Local Hugging Face Transformers adapter for supported vision-language checkpoints."""

from __future__ import annotations

import gc
import json
import math
import os
import sys
from functools import wraps
from pathlib import Path
from typing import Any

from usvqa.models.base import AdapterError, AdapterResponse, ModelAdapter, ModelRequest
from usvqa.models.constrained_decoding import ChoiceTokenConstraint


SUPPORTED_ARCHITECTURES = {
    "Qwen2_5_VLForConditionalGeneration",
    "Qwen3VLForConditionalGeneration",
    "Qwen3VLMoeForConditionalGeneration",
    "Gemma3ForConditionalGeneration",
    "InternVLForConditionalGeneration",
    "InternVLChatModel",
    "LlavaQwen2ForCausalLM",
    "LlavaMistralForCausalLM",
    "LLaVAOneVision1_5_ForConditionalGeneration",
    "Glm4vForConditionalGeneration",
    "MiniCPMV",
}
QWEN_ARCHITECTURES = {
    "Qwen2_5_VLForConditionalGeneration",
    "Qwen3VLForConditionalGeneration",
    "Qwen3VLMoeForConditionalGeneration",
}
PROCESS_VISION_INFO_ARCHITECTURES = QWEN_ARCHITECTURES | {
    "LLaVAOneVision1_5_ForConditionalGeneration",
}
NATIVE_VIDEO_ARCHITECTURES = PROCESS_VISION_INFO_ARCHITECTURES | {
    "Glm4vForConditionalGeneration",
    "MiniCPMV",
}
LAST_TOKEN_LOGITS_ARCHITECTURES = {
    "Gemma3ForConditionalGeneration",
    "InternVLForConditionalGeneration",
}
STANDARD_ATTENTION_IMPLEMENTATIONS = {"eager", "sdpa", "flex_attention"}
TOKENWISE_MLP_CHUNK_ARCHITECTURES = {
    "Gemma3ForConditionalGeneration",
    "InternVLForConditionalGeneration",
}


def _standard_processor_options(
    architecture: str, *, qwen_cap_pixels_per_frame: bool
) -> dict[str, Any]:
    if architecture not in QWEN_ARCHITECTURES:
        return {}
    return {"cap_pixels_per_frame": qwen_cap_pixels_per_frame}


def _enable_cuda_expandable_segments() -> None:
    key = "PYTORCH_CUDA_ALLOC_CONF"
    options = [
        option.strip()
        for option in os.environ.get(key, "").split(",")
        if option.strip()
    ]
    options = [
        option
        for option in options
        if option.split(":", 1)[0].strip() != "expandable_segments"
    ]
    options.append("expandable_segments:True")
    os.environ[key] = ",".join(options)


class LocalTransformersAdapter(ModelAdapter):
    """Run a supported local vision-language checkpoint on one CUDA device."""

    provider = "local_transformers"

    def __init__(self, *, repo_root: Path, model_config: dict[str, Any]) -> None:
        self.repo_root = repo_root.resolve()
        self.model = str(model_config["name"])
        self.model_version = _optional_string(model_config.get("requested_version"))
        self.max_new_tokens = int(model_config["max_output_tokens"])
        self.temperature = float(model_config["temperature"])
        self.device_placement = str(model_config.get("device_placement", "single_gpu"))
        self.max_gpu_memory_gib = model_config.get("max_gpu_memory_gib")
        self.max_cpu_memory_gib = model_config.get("max_cpu_memory_gib")
        self.release_cuda_cache_after_request = bool(
            model_config.get("release_cuda_cache_after_request", False)
        )
        self.cuda_allocator_expandable_segments = bool(
            model_config.get("cuda_allocator_expandable_segments", False)
        )
        self.qwen_cap_pixels_per_frame = bool(
            model_config.get("qwen_cap_pixels_per_frame", False)
        )
        self.standard_attention_implementation = str(
            model_config.get("standard_attention_implementation", "sdpa")
        )
        raw_standard_vision_batch_size = model_config.get("standard_vision_batch_size")
        self.standard_vision_batch_size = (
            None
            if raw_standard_vision_batch_size is None
            else int(raw_standard_vision_batch_size)
        )
        raw_image_max_pixels = model_config.get("image_max_pixels")
        self.image_max_pixels = (
            None if raw_image_max_pixels is None else int(raw_image_max_pixels)
        )
        raw_internvl_batch_size = model_config.get("internvl_vision_batch_size")
        self.internvl_vision_batch_size = (
            None if raw_internvl_batch_size is None else int(raw_internvl_batch_size)
        )
        raw_llava_batch_size = model_config.get("llava_vision_batch_size")
        self.llava_vision_batch_size = (
            None if raw_llava_batch_size is None else int(raw_llava_batch_size)
        )
        self.llava_attention_implementation = _optional_string(
            model_config.get("llava_attention_implementation")
        )
        raw_hf_internvl_batch_size = model_config.get("hf_internvl_vision_batch_size")
        self.hf_internvl_vision_batch_size = (
            None if raw_hf_internvl_batch_size is None else int(raw_hf_internvl_batch_size)
        )
        raw_mlp_chunk_size = model_config.get("language_mlp_token_chunk_size")
        self.language_mlp_token_chunk_size = (
            None if raw_mlp_chunk_size is None else int(raw_mlp_chunk_size)
        )
        self.internvl_llm_attention_implementation = _optional_string(
            model_config.get("internvl_llm_attention_implementation")
        )
        raw_internvl_max_length = model_config.get(
            "internvl_tokenizer_model_max_length"
        )
        self.internvl_tokenizer_model_max_length = (
            None if raw_internvl_max_length is None else int(raw_internvl_max_length)
        )
        raw_internvl_image_size = model_config.get("internvl_image_size")
        self.internvl_image_size_configured = raw_internvl_image_size is not None
        self.internvl_image_size = (
            448 if raw_internvl_image_size is None else int(raw_internvl_image_size)
        )
        self._validate_config(model_config)

        path_env_var = str(model_config["credential_env_var"])
        configured_path = os.environ.get(path_env_var)
        if not configured_path:
            raise AdapterError(
                f"Local model path environment variable is not set: {path_env_var}",
                code="model_path_not_configured",
                retryable=False,
            )
        model_path = Path(configured_path).expanduser()
        if not model_path.is_absolute():
            model_path = self.repo_root / model_path
        self.model_path = model_path.resolve()
        if not self.model_path.is_dir():
            raise AdapterError(
                f"Local model directory does not exist: {self.model_path}",
                code="model_path_missing",
                retryable=False,
            )

        if self.cuda_allocator_expandable_segments:
            _enable_cuda_expandable_segments()
        self._load_runtime()

    def _validate_config(self, model_config: dict[str, Any]) -> None:
        if model_config["input_transport"] not in {"multi_image", "native_video"}:
            raise AdapterError(
                "LocalTransformersAdapter supports multi_image and native_video input",
                code="unsupported_input_transport",
                retryable=False,
            )
        if int(model_config["concurrency"]) != 1:
            raise AdapterError(
                "LocalTransformersAdapter v1 requires concurrency=1",
                code="unsupported_concurrency",
                retryable=False,
            )
        if self.device_placement not in {"single_gpu", "auto_cpu_offload"}:
            raise AdapterError(
                f"Unsupported local device placement: {self.device_placement}",
                code="unsupported_device_placement",
                retryable=False,
            )
        if self.device_placement == "auto_cpu_offload" and (
            self.max_gpu_memory_gib is None or self.max_cpu_memory_gib is None
        ):
            raise AdapterError(
                "auto_cpu_offload requires max_gpu_memory_gib and max_cpu_memory_gib",
                code="missing_device_memory_limit",
                retryable=False,
            )
        if self.hf_internvl_vision_batch_size is not None and self.hf_internvl_vision_batch_size < 1:
            raise AdapterError(
                "hf_internvl_vision_batch_size must be positive",
                code="invalid_vision_batch_size",
                retryable=False,
            )
        if self.standard_vision_batch_size is not None and self.standard_vision_batch_size < 1:
            raise AdapterError(
                "standard_vision_batch_size must be positive",
                code="invalid_vision_batch_size",
                retryable=False,
            )
        if self.standard_attention_implementation not in STANDARD_ATTENTION_IMPLEMENTATIONS:
            raise AdapterError(
                "standard_attention_implementation must be eager, sdpa, or flex_attention",
                code="invalid_attention_implementation",
                retryable=False,
            )
        if self.image_max_pixels is not None and self.image_max_pixels < 1:
            raise AdapterError(
                "image_max_pixels must be positive",
                code="invalid_image_max_pixels",
                retryable=False,
            )
        if self.llava_vision_batch_size is not None and self.llava_vision_batch_size < 1:
            raise AdapterError(
                "llava_vision_batch_size must be positive",
                code="invalid_vision_batch_size",
                retryable=False,
            )
        if self.llava_attention_implementation not in {None, "eager", "sdpa", "flash_attention_2"}:
            raise AdapterError(
                "llava_attention_implementation must be eager, sdpa, or flash_attention_2",
                code="invalid_attention_implementation",
                retryable=False,
            )
        if self.language_mlp_token_chunk_size is not None and self.language_mlp_token_chunk_size < 1:
            raise AdapterError(
                "language_mlp_token_chunk_size must be positive",
                code="invalid_mlp_chunk_size",
                retryable=False,
            )

    @staticmethod
    def _validate_decoding_policy(request: ModelRequest) -> None:
        if request.decoding_policy not in {"free_text_v1", "constrained_choice_v1"}:
            raise AdapterError(
                f"Unsupported decoding policy: {request.decoding_policy}",
                code="unsupported_decoding_policy",
                retryable=False,
            )

    def _load_runtime(self) -> None:
        try:
            import torch
            import transformers
            from transformers import AutoConfig, AutoProcessor
        except ImportError as error:
            raise AdapterError(
                f"Local inference dependency is missing: {error}",
                code="missing_local_inference_dependency",
                retryable=False,
            ) from error
        if not torch.cuda.is_available():
            raise AdapterError(
                "CUDA is required by LocalTransformersAdapter v1",
                code="cuda_unavailable",
                retryable=False,
            )

        try:
            architectures = _checkpoint_architectures(self.model_path)
            if len(architectures) != 1 or architectures[0] not in SUPPORTED_ARCHITECTURES:
                raise ValueError(
                    f"Unsupported checkpoint architectures: {architectures}; "
                    f"expected one of {sorted(SUPPORTED_ARCHITECTURES)}"
                )
            self._architecture = architectures[0]
            if (
                (
                    self.llava_vision_batch_size is not None
                    or self.llava_attention_implementation is not None
                )
                and self._architecture
                not in {"LlavaQwen2ForCausalLM", "LlavaMistralForCausalLM"}
            ):
                raise ValueError(
                    "LLaVA runtime options are only supported by the legacy LLaVA runtimes"
                )
            if (
                self.device_placement == "auto_cpu_offload"
                and self._architecture in {"LlavaQwen2ForCausalLM", "LlavaMistralForCausalLM"}
            ):
                raise ValueError(
                    "auto_cpu_offload is not supported by the LLaVA legacy runtime"
                )
            if (
                self._has_internvl_runtime_options()
                and self._architecture != "InternVLChatModel"
            ):
                raise ValueError(
                    "InternVL runtime options are only supported by InternVLChatModel"
                )
            if self._architecture == "InternVLChatModel":
                self._load_internvl_runtime(torch, transformers)
            elif self._architecture == "LlavaQwen2ForCausalLM":
                self._load_huatuo_runtime(torch, transformers)
            elif self._architecture == "LlavaMistralForCausalLM":
                self._load_llava_med_runtime(torch, transformers)
            elif self._architecture == "LLaVAOneVision1_5_ForConditionalGeneration":
                self._load_remote_standard_runtime(torch, transformers)
            elif self._architecture == "MiniCPMV":
                self._load_minicpm_runtime(torch, transformers)
            elif self._architecture == "Glm4vForConditionalGeneration":
                self._load_glm_runtime(torch, transformers)
            else:
                self._load_standard_runtime(torch, transformers, AutoConfig, AutoProcessor)
        except Exception as error:
            raise AdapterError(
                f"Failed to load local model from {self.model_path}: {error}",
                code="model_load_failed",
                retryable=False,
            ) from error
        self._torch = torch
        if self._architecture in PROCESS_VISION_INFO_ARCHITECTURES:
            try:
                from qwen_vl_utils import process_vision_info
            except ImportError as error:
                raise AdapterError(
                    f"Qwen local inference dependency is missing: {error}",
                    code="missing_local_inference_dependency",
                    retryable=False,
                ) from error
            self._process_vision_info = process_vision_info
        else:
            self._process_vision_info = None

    def _load_remote_standard_runtime(self, torch: Any, transformers: Any) -> None:
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

        ROPE_INIT_FUNCTIONS.setdefault("default", _legacy_default_rope_parameters)
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(self.model_path),
            trust_remote_code=True,
            local_files_only=True,
            fix_mistral_regex=True,
        )
        checkpoint_config = transformers.AutoConfig.from_pretrained(
            str(self.model_path),
            trust_remote_code=True,
            local_files_only=True,
        )
        # LLaVA-OneVision 1.5 predates Transformers 5's requirement that the
        # nested text config own its special-token IDs.
        for config in (checkpoint_config, checkpoint_config.text_config):
            config.pad_token_id = tokenizer.pad_token_id
            config.eos_token_id = tokenizer.eos_token_id
            config.bos_token_id = tokenizer.bos_token_id
        placement_args = (
            {
                "device_map": _auto_offload_device_map(self.max_gpu_memory_gib),
                "max_memory": _auto_offload_max_memory(
                    cuda_device_count=torch.cuda.device_count(),
                    max_gpu_memory_gib=self.max_gpu_memory_gib,
                    max_cpu_memory_gib=self.max_cpu_memory_gib,
                ),
                "offload_buffers": True,
            }
            if self.device_placement == "auto_cpu_offload"
            else {"device_map": {"": 0}}
        )
        self._model_impl = transformers.AutoModelForCausalLM.from_pretrained(
            str(self.model_path),
            config=checkpoint_config,
            key_mapping={
                "^visual": "model.visual",
                r"^model(?!\.(language_model|visual))": "model.language_model",
            },
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
            local_files_only=True,
            low_cpu_mem_usage=True,
            **placement_args,
        ).eval()
        _patch_lm_head_to_last_token(self._model_impl)
        self._processor = transformers.AutoProcessor.from_pretrained(
            str(self.model_path),
            trust_remote_code=True,
            local_files_only=True,
        )
        if self.image_max_pixels is not None:
            _configure_image_processor_max_pixels(
                self._processor, max_pixels=self.image_max_pixels
            )

    def _load_minicpm_runtime(self, torch: Any, transformers: Any) -> None:
        if self.device_placement != "single_gpu":
            raise ValueError("MiniCPMV currently requires single_gpu placement")
        checkpoint_config = transformers.AutoConfig.from_pretrained(
            str(self.model_path),
            trust_remote_code=True,
            local_files_only=True,
        )
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        model_class = get_class_from_dynamic_module(
            checkpoint_config.auto_map["AutoModel"],
            str(self.model_path),
            local_files_only=True,
        )
        if not hasattr(model_class, "all_tied_weights_keys"):
            model_class.all_tied_weights_keys = {}
        self._model_impl = model_class.from_pretrained(
            str(self.model_path),
            config=checkpoint_config,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
            local_files_only=True,
            low_cpu_mem_usage=True,
        ).eval().to("cuda")
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(self.model_path),
            trust_remote_code=True,
            local_files_only=True,
        )
        self._processor = transformers.AutoProcessor.from_pretrained(
            str(self.model_path),
            trust_remote_code=True,
            local_files_only=True,
        )

    def _load_glm_runtime(self, torch: Any, transformers: Any) -> None:
        if self.device_placement != "single_gpu":
            raise ValueError("Glm4v currently requires single_gpu placement")
        self._model_impl = transformers.Glm4vForConditionalGeneration.from_pretrained(
            str(self.model_path),
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
            low_cpu_mem_usage=True,
        ).eval().to("cuda")
        _patch_glm_placeholder_mask(self._model_impl, torch)
        self._processor = transformers.AutoProcessor.from_pretrained(
            str(self.model_path),
            local_files_only=True,
        )

    def _has_internvl_runtime_options(self) -> bool:
        return any(
            (
                self.internvl_vision_batch_size is not None,
                self.internvl_llm_attention_implementation is not None,
                self.internvl_tokenizer_model_max_length is not None,
                self.internvl_image_size_configured,
            )
        )

    def _load_standard_runtime(
        self,
        torch: Any,
        transformers: Any,
        auto_config: Any,
        auto_processor: Any,
    ) -> None:
        checkpoint_config = auto_config.from_pretrained(
            str(self.model_path),
            local_files_only=True,
        )
        architectures = list(checkpoint_config.architectures or [])
        if architectures != [self._architecture]:
            raise ValueError(
                f"Checkpoint architecture changed while loading: {architectures}"
            )
        model_class = getattr(transformers, self._architecture)
        placement_args: dict[str, Any]
        if self.device_placement == "auto_cpu_offload":
            placement_args = {
                "device_map": _auto_offload_device_map(self.max_gpu_memory_gib),
                "max_memory": _auto_offload_max_memory(
                    cuda_device_count=torch.cuda.device_count(),
                    max_gpu_memory_gib=self.max_gpu_memory_gib,
                    max_cpu_memory_gib=self.max_cpu_memory_gib,
                ),
                "offload_buffers": True,
            }
        else:
            placement_args = {"device_map": {"": 0}}
        self._model_impl = model_class.from_pretrained(
            str(self.model_path),
            dtype=torch.bfloat16,
            attn_implementation=self.standard_attention_implementation,
            local_files_only=True,
            low_cpu_mem_usage=True,
            **placement_args,
        ).eval()
        if self.standard_vision_batch_size is not None:
            if self._architecture != "Gemma3ForConditionalGeneration":
                raise ValueError(
                    "standard_vision_batch_size is only supported by Gemma 3 runtimes"
                )
            _enable_standard_vision_chunking(
                self._model_impl,
                batch_size=self.standard_vision_batch_size,
                torch=torch,
            )
        if self.hf_internvl_vision_batch_size is not None:
            if self._architecture != "InternVLForConditionalGeneration":
                raise ValueError(
                    "hf_internvl_vision_batch_size is only supported by "
                    "InternVLForConditionalGeneration"
                )
            original_get_image_features = self._model_impl.model.get_image_features

            @wraps(original_get_image_features)
            def chunked_get_image_features(pixel_values: Any, *args: Any, **kwargs: Any) -> Any:
                return _extract_hf_internvl_features_in_chunks(
                    original_get_image_features,
                    pixel_values,
                    *args,
                    batch_size=self.hf_internvl_vision_batch_size,
                    torch=torch,
                    **kwargs,
                )

            self._model_impl.model.get_image_features = chunked_get_image_features
        if self.language_mlp_token_chunk_size is not None:
            if self._architecture not in TOKENWISE_MLP_CHUNK_ARCHITECTURES:
                raise ValueError(
                    "language_mlp_token_chunk_size is only supported by Gemma 3 "
                    "and Hugging Face InternVL runtimes"
                )
            for layer in self._model_impl.model.language_model.layers:
                layer.mlp.forward = _chunk_tokenwise_forward(
                    layer.mlp.forward,
                    chunk_size=self.language_mlp_token_chunk_size,
                    torch=torch,
                )
        self._processor = auto_processor.from_pretrained(
            str(self.model_path),
            local_files_only=True,
        )

    def _load_internvl_runtime(self, torch: Any, transformers: Any) -> None:
        checkpoint_config = transformers.AutoConfig.from_pretrained(
            str(self.model_path),
            trust_remote_code=True,
            local_files_only=True,
        )
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        model_class = get_class_from_dynamic_module(
            checkpoint_config.auto_map["AutoModel"],
            str(self.model_path),
            local_files_only=True,
        )
        if not hasattr(model_class, "all_tied_weights_keys"):
            # InternVL3.5's checkpoint code predates the Transformers 5 loader.
            # Its config disables tied embeddings, so the required mapping is empty.
            model_class.all_tied_weights_keys = {}
        placement_args: dict[str, Any]
        if self.device_placement == "auto_cpu_offload":
            placement_args = {
                "device_map": _auto_offload_device_map(self.max_gpu_memory_gib),
                "max_memory": _auto_offload_max_memory(
                    cuda_device_count=torch.cuda.device_count(),
                    max_gpu_memory_gib=self.max_gpu_memory_gib,
                    max_cpu_memory_gib=self.max_cpu_memory_gib,
                ),
                "offload_buffers": True,
            }
        else:
            placement_args = {"device_map": {"": 0}}
        self._model_impl = model_class.from_pretrained(
            str(self.model_path),
            config=checkpoint_config,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            use_flash_attn=False,
            trust_remote_code=True,
            local_files_only=True,
            **placement_args,
        ).eval()
        if self.internvl_llm_attention_implementation is not None:
            self._model_impl.language_model.config._attn_implementation = (
                self.internvl_llm_attention_implementation
            )
        self._model_impl.num_image_token = _internvl_num_image_tokens(
            image_size=self.internvl_image_size,
            patch_size=int(self._model_impl.patch_size),
            downsample_ratio=float(self._model_impl.downsample_ratio),
        )
        if self.internvl_vision_batch_size is not None:
            original_extract_feature = self._model_impl.extract_feature

            @wraps(original_extract_feature)
            def chunked_extract_feature(pixel_values: Any) -> Any:
                return _extract_features_in_chunks(
                    original_extract_feature,
                    pixel_values,
                    batch_size=self.internvl_vision_batch_size,
                    torch=torch,
                )

            self._model_impl.extract_feature = chunked_extract_feature
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(self.model_path),
            trust_remote_code=True,
            use_fast=False,
            fix_mistral_regex=True,
            local_files_only=True,
        )
        if self.internvl_tokenizer_model_max_length is not None:
            declared_max_length = int(
                self._model_impl.language_model.config.max_position_embeddings
            )
            if self.internvl_tokenizer_model_max_length > declared_max_length:
                raise ValueError(
                    "InternVL tokenizer model_max_length cannot exceed the language "
                    f"model limit ({declared_max_length})"
                )
            self._tokenizer.model_max_length = self.internvl_tokenizer_model_max_length
        self._processor = None

    def _load_huatuo_runtime(self, torch: Any, transformers: Any) -> None:
        official_root = self.repo_root / "external" / "HuatuoGPT-Vision"
        if not (official_root / "llava").is_dir():
            raise FileNotFoundError(
                "HuatuoGPT-Vision official inference code is missing at "
                f"{official_root}"
            )
        official_path = str(official_root)
        if official_path not in sys.path:
            sys.path.insert(0, official_path)
        from llava.model.language_model.llava_qwen2 import LlavaQwen2ForCausalLM

        self._model_impl = LlavaQwen2ForCausalLM.from_pretrained(
            str(self.model_path),
            # Transformers 5 loads the language model under a meta-device
            # context. Load the independently stored vision tower afterwards,
            # outside that context.
            init_vision_encoder_from_ckpt=False,
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation=self.llava_attention_implementation,
        ).eval().to("cuda")
        self._model_impl.config.tokenizer_model_max_length = int(
            self._model_impl.config.max_position_embeddings
        )
        def compatible_forward(
            input_ids: Any = None,
            attention_mask: Any = None,
            position_ids: Any = None,
            past_key_values: Any = None,
            inputs_embeds: Any = None,
            labels: Any = None,
            use_cache: Any = None,
            logits_to_keep: Any = 0,
            **kwargs: Any,
        ) -> Any:
            kwargs.pop("cache_position", None)
            legacy_logits_to_keep = kwargs.pop("num_logits_to_keep", None)
            if legacy_logits_to_keep is not None:
                logits_to_keep = legacy_logits_to_keep
            return super(type(self._model_impl), self._model_impl).forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        self._model_impl.forward = compatible_forward
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(self.model_path),
            local_files_only=True,
        )
        self._tokenizer.pad_token_id = self._tokenizer.eos_token_id
        vision_tower = self._model_impl.get_vision_tower()
        if not vision_tower.is_loaded:
            vision_tower.load_model()
        vision_tower.to(dtype=torch.bfloat16, device="cuda")
        self._enable_llava_vision_chunking(torch)
        self._processor = vision_tower.image_processor

    def _load_llava_med_runtime(self, torch: Any, transformers: Any) -> None:
        official_root = self.repo_root / "external" / "HuatuoGPT-Vision"
        official_path = str(official_root)
        if official_path not in sys.path:
            sys.path.insert(0, official_path)
        from usvqa.models.providers.llava_mistral_compat import (
            LlavaMistralConfig,
            LlavaMistralForCausalLM,
        )

        checkpoint_config = LlavaMistralConfig.from_pretrained(
            str(self.model_path), local_files_only=True
        )
        local_vision_tower = (
            self.repo_root
            / "checkpoints"
            / "FreedomIntelligence"
            / "HuatuoGPT-Vision-7B"
            / "vit"
            / "clip_vit_large_patch14_336"
        )
        if not local_vision_tower.is_dir():
            raise FileNotFoundError(
                "The local CLIP ViT-L/14-336 support files are missing at "
                f"{local_vision_tower}"
            )
        checkpoint_config.mm_vision_tower = str(local_vision_tower)
        self._model_impl = LlavaMistralForCausalLM.from_pretrained(
            str(self.model_path),
            config=checkpoint_config,
            init_vision_encoder_from_ckpt=False,
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation=self.llava_attention_implementation,
        ).eval().to("cuda")
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            fix_mistral_regex=True,
        )
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id
        vision_tower = self._model_impl.get_vision_tower()
        if not vision_tower.is_loaded:
            vision_tower.load_model()
        _load_embedded_llava_vision_weights(
            model_path=self.model_path,
            vision_model=vision_tower.vision_tower,
        )
        vision_tower.to(dtype=torch.bfloat16, device="cuda")
        self._enable_llava_vision_chunking(torch)
        self._processor = vision_tower.image_processor

    def _enable_llava_vision_chunking(self, torch: Any) -> None:
        if self.llava_vision_batch_size is None:
            return
        original_encode_images = self._model_impl.encode_images

        @wraps(original_encode_images)
        def chunked_encode_images(images: Any) -> Any:
            return _extract_features_in_chunks(
                original_encode_images,
                images,
                batch_size=self.llava_vision_batch_size,
                torch=torch,
            )

        self._model_impl.encode_images = chunked_encode_images

    def generate(self, request: ModelRequest) -> AdapterResponse:
        try:
            self._validate_decoding_policy(request)
            if self._architecture == "InternVLChatModel":
                return self._generate_internvl(request)
            if self._architecture == "LlavaQwen2ForCausalLM":
                return self._generate_huatuo(request)
            if self._architecture == "LlavaMistralForCausalLM":
                return self._generate_huatuo(request)
            if self._architecture == "MiniCPMV":
                return self._generate_minicpm(request)
            if self._architecture == "Glm4vForConditionalGeneration":
                return self._generate_glm(request)
            return self._generate_standard(request)
        except AdapterError:
            raise
        except Exception as error:
            raise AdapterError(
                f"Local model inference failed: {error}",
                code="local_inference_error",
                retryable=False,
            ) from error
        finally:
            if self.release_cuda_cache_after_request:
                gc.collect()
                self._torch.cuda.empty_cache()

    def _generate_standard(self, request: ModelRequest) -> AdapterResponse:
        payload = _build_adapter_payload(self.repo_root, request, self._architecture)
        messages = payload["messages"]
        rendered = self._processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if self._architecture in PROCESS_VISION_INFO_ARCHITECTURES:
            image_inputs, video_inputs = self._process_vision_info(messages)
            inputs = self._processor(
                text=[rendered],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
                **_standard_processor_options(
                    self._architecture,
                    qwen_cap_pixels_per_frame=self.qwen_cap_pixels_per_frame,
                ),
            )
            if self._architecture == "LLaVAOneVision1_5_ForConditionalGeneration":
                inputs.pop("mm_token_type_ids", None)
                inputs.pop("second_per_grid_ts", None)
        else:
            images = _load_images(self.repo_root, request)
            image_batch = [images] if self._architecture == "Gemma3ForConditionalGeneration" else images
            inputs = self._processor(
                text=[rendered],
                images=image_batch,
                padding=True,
                return_tensors="pt",
            )
        inputs = inputs.to("cuda")
        tokenizer = self._processor.tokenizer
        generation_args, constraint = self._generation_args(
            request,
            tokenizer=tokenizer,
            eos_token_id=tokenizer.eos_token_id,
        )
        if self._architecture in LAST_TOKEN_LOGITS_ARCHITECTURES:
            # Generation only consumes the final prefix position. Avoid allocating
            # vocabulary logits for every visual token in long multi-image prefixes.
            generation_args["logits_to_keep"] = 1
        with self._torch.inference_mode():
            generated_ids = self._model_impl.generate(**inputs, **generation_args)
        generated_ids_trimmed = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self._finalize_output(
            request=request,
            constraint=constraint,
            generated_token_ids=generated_ids_trimmed[0].tolist(),
            decoded_text=self._processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0],
        )
        input_tokens = int(inputs.input_ids.numel())
        output_tokens = sum(int(token_ids.numel()) for token_ids in generated_ids_trimmed)
        return self._response(output_text, input_tokens, output_tokens)

    def _generate_glm(self, request: ModelRequest) -> AdapterResponse:
        messages = _build_messages(self.repo_root, request)
        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")
        inputs.pop("token_type_ids", None)
        multimodal_types = inputs.get("mm_token_type_ids")
        if multimodal_types is not None:
            inputs["input_ids"] = inputs.input_ids.clone()
            inputs["input_ids"][multimodal_types == 2] = int(
                self._model_impl.config.video_token_id
            )
        tokenizer = self._processor.tokenizer
        generation_args, constraint = self._generation_args(
            request,
            tokenizer=tokenizer,
            eos_token_id=tokenizer.eos_token_id,
        )
        with self._torch.inference_mode():
            generated_ids = self._model_impl.generate(**inputs, **generation_args)
        prompt_length = int(inputs.input_ids.shape[1])
        generated_ids_trimmed = generated_ids[:, prompt_length:]
        output_text = self._finalize_output(
            request=request,
            constraint=constraint,
            generated_token_ids=generated_ids_trimmed[0].tolist(),
            decoded_text=self._processor.decode(
                generated_ids_trimmed[0],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            ),
        )
        return self._response(
            output_text,
            int(inputs.input_ids.numel()),
            int(generated_ids_trimmed.numel()),
        )

    def _generate_minicpm(self, request: ModelRequest) -> AdapterResponse:
        images, temporal_ids = _minicpm_media(self.repo_root, request)
        placeholder = "(<image>./</image>)"
        content = "\n".join([*[placeholder] * len(images), request.prompt])
        rendered = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self._processor(
            [rendered],
            [images],
            max_slice_nums=1,
            use_image_id=False,
            temporal_ids=temporal_ids,
            return_tensors="pt",
            max_length=16384,
        ).to("cuda")
        input_tokens = int(inputs.input_ids.numel())
        inputs.pop("image_sizes", None)
        generation_args, constraint = self._generation_args(
            request,
            tokenizer=self._tokenizer,
            eos_token_id=self._tokenizer.eos_token_id,
        )
        # MiniCPMV supplies its own list of terminal tokens to the inner LLM.
        generation_args.pop("eos_token_id", None)
        with self._torch.inference_mode():
            generated_ids = self._model_impl.generate(
                **inputs,
                tokenizer=self._tokenizer,
                decode_text=False,
                **generation_args,
            )
        decoded_text = self._processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        output_text = self._finalize_output(
            request=request,
            constraint=constraint,
            generated_token_ids=None,
            decoded_text=decoded_text,
        )
        return self._response(output_text, input_tokens, int(generated_ids.numel()))

    def _generate_internvl(self, request: ModelRequest) -> AdapterResponse:
        images = _load_images(self.repo_root, request)
        pixel_values = _internvl_pixel_values(
            images,
            self._torch,
            image_size=self.internvl_image_size,
        )
        if pixel_values is not None:
            pixel_values = pixel_values.to(dtype=self._torch.bfloat16, device="cuda")
        payload = _build_adapter_payload(self.repo_root, request, self._architecture)
        question = payload["prompt"]
        generation_args, constraint = self._generation_args(
            request,
            tokenizer=self._tokenizer,
            eos_token_id=self._tokenizer.eos_token_id,
        )
        with self._torch.inference_mode():
            output_text = self._model_impl.chat(
                self._tokenizer,
                pixel_values,
                question,
                generation_args,
                history=None,
                num_patches_list=[1] * len(images),
            )
        output_tokens = len(
            self._tokenizer(str(output_text), add_special_tokens=False).input_ids
        )
        finalized = self._finalize_output(
            request=request,
            constraint=constraint,
            generated_token_ids=None,
            decoded_text=str(output_text),
        )
        return self._response(finalized, None, output_tokens)

    def _generate_huatuo(self, request: ModelRequest) -> AdapterResponse:
        images = _load_images(self.repo_root, request)
        payload = _build_adapter_payload(self.repo_root, request, self._architecture)
        formatted = payload["prompt"]
        input_ids = _huatuo_tokenizer_image_token(
            formatted,
            self._tokenizer,
            image_token_index=-200,
            torch=self._torch,
        ).unsqueeze(0).to("cuda")
        image_tensors = _huatuo_pixel_values(images, self._processor, self._torch)
        if image_tensors is not None:
            image_tensors = image_tensors.to(dtype=self._torch.bfloat16, device="cuda")
        generation_args, constraint = self._generation_args(
            request,
            tokenizer=self._tokenizer,
            eos_token_id=self._tokenizer.eos_token_id,
        )
        generation_args = {
            **generation_args,
            "eos_token_id": self._tokenizer.eos_token_id,
            "pad_token_id": self._tokenizer.pad_token_id,
            "use_cache": True,
        }
        if self._architecture == "LlavaQwen2ForCausalLM":
            generation_args["logits_to_keep"] = 1
        attention_mask = self._torch.ones_like(input_ids, dtype=self._torch.bool)
        with self._torch.inference_mode():
            (
                _,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _,
            ) = self._model_impl.prepare_inputs_labels_for_multimodal_new(
                input_ids,
                None,
                attention_mask,
                None,
                None,
                image_tensors,
            )
            generated_ids = super(
                type(self._model_impl), self._model_impl
            ).generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **generation_args,
            )
        decoded_text = self._tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
        output_text = self._finalize_output(
            request=request,
            constraint=constraint,
            generated_token_ids=generated_ids[0].tolist(),
            decoded_text=decoded_text,
        )
        output_tokens = int(generated_ids.numel())
        input_tokens = int(attention_mask.sum().item())
        return self._response(output_text, input_tokens, output_tokens)

    def _generation_args(
        self,
        request: ModelRequest,
        *,
        tokenizer: Any,
        eos_token_id: int | None,
    ) -> tuple[dict[str, Any], ChoiceTokenConstraint | None]:
        result: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
        }
        if self.temperature > 0:
            result["temperature"] = self.temperature
        if request.decoding_policy == "free_text_v1":
            return result, None
        if eos_token_id is None:
            raise AdapterError(
                "Tokenizer has no EOS token for constrained decoding",
                code="constrained_decode_missing_eos",
                retryable=False,
            )
        constraint = ChoiceTokenConstraint(
            tokenizer=tokenizer,
            choices=request.allowed_choice_ids,
            eos_token_id=eos_token_id,
        )
        result.update(
            {
                "max_new_tokens": constraint.max_new_tokens,
                "prefix_allowed_tokens_fn": constraint,
                "eos_token_id": int(eos_token_id),
            }
        )
        return result, constraint

    @staticmethod
    def _finalize_output(
        *,
        request: ModelRequest,
        constraint: ChoiceTokenConstraint | None,
        generated_token_ids: list[int] | None,
        decoded_text: str,
    ) -> str:
        if constraint is None:
            return decoded_text
        try:
            choice = (
                constraint.choice_from_token_ids(generated_token_ids)
                if generated_token_ids is not None
                else constraint.choice_from_text(decoded_text)
            )
        except ValueError as error:
            raise AdapterError(
                f"Constrained decoder produced an invalid choice: {error}",
                code="constrained_decode_invalid",
                retryable=False,
            ) from error
        if choice not in request.allowed_choice_ids:
            raise AdapterError(
                f"Constrained decoder selected a disallowed choice: {choice}",
                code="constrained_decode_invalid",
                retryable=False,
            )
        return json.dumps({"answer": choice}, ensure_ascii=False, separators=(",", ":"))

    def _response(
        self,
        output_text: str,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> AdapterResponse:
        total_tokens = (
            input_tokens + output_tokens
            if input_tokens is not None and output_tokens is not None
            else None
        )
        return AdapterResponse(
            raw_response=output_text,
            model_version=self.model_version,
            usage={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "cached_input_tokens": 0,
            },
        )


def _patch_lm_head_to_last_token(model: Any) -> None:
    """Avoid full-sequence vocabulary logits in legacy inference-only runtimes."""
    original_forward = model.lm_head.forward

    @wraps(original_forward)
    def last_token_forward(hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
        return original_forward(hidden_states[..., -1:, :], *args, **kwargs)

    model.lm_head.forward = last_token_forward


def _configure_image_processor_max_pixels(processor: Any, *, max_pixels: int) -> None:
    image_processor = getattr(processor, "image_processor", None)
    size = getattr(image_processor, "size", None)
    if image_processor is None or size is None:
        raise ValueError("image_max_pixels requires a longest-edge image processor")
    if isinstance(size, dict):
        if "longest_edge" not in size:
            raise ValueError("image_max_pixels requires a longest-edge image processor")
        size["longest_edge"] = max_pixels
    elif hasattr(size, "longest_edge"):
        size.longest_edge = max_pixels
    else:
        raise ValueError("image_max_pixels requires a longest-edge image processor")
    image_processor.max_pixels = max_pixels


def _checkpoint_architectures(model_path: Path) -> list[str]:
    config_path = model_path / "config.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    architectures = payload.get("architectures")
    if not isinstance(architectures, list) or not all(
        isinstance(value, str) for value in architectures
    ):
        raise ValueError(f"Invalid architectures in {config_path}")
    return architectures


def _load_embedded_llava_vision_weights(*, model_path: Path, vision_model: Any) -> None:
    """Restore the vision tower stored in a legacy sharded LLaVA checkpoint."""

    index_path = model_path / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing sharded checkpoint index: {index_path}")
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    # Transformers 5 returns the inner CLIP vision transformer here, whose
    # state-dict keys start at ``embeddings`` rather than ``vision_model``.
    prefix = "model.vision_tower.vision_tower.vision_model."
    selected = {
        key: shard for key, shard in weight_map.items() if key.startswith(prefix)
    }
    if not selected:
        raise ValueError(f"No embedded LLaVA vision weights found in {index_path}")

    from safetensors import safe_open

    state_dict: dict[str, Any] = {}
    for shard_name in sorted(set(selected.values())):
        shard_keys = [key for key, shard in selected.items() if shard == shard_name]
        with safe_open(str(model_path / shard_name), framework="pt", device="cpu") as shard:
            for key in shard_keys:
                state_dict[key.removeprefix(prefix)] = shard.get_tensor(key)
    vision_model.load_state_dict(state_dict, strict=True)


def _auto_offload_max_memory(
    *,
    cuda_device_count: int,
    max_gpu_memory_gib: int | float | list[int | float],
    max_cpu_memory_gib: int | float,
) -> dict[int | str, str]:
    if cuda_device_count < 1:
        raise ValueError("auto_cpu_offload requires at least one visible CUDA device")
    if isinstance(max_gpu_memory_gib, list):
        if len(max_gpu_memory_gib) != cuda_device_count:
            raise ValueError(
                "max_gpu_memory_gib list must match the visible CUDA device count"
            )
        gpu_limits = max_gpu_memory_gib
    else:
        gpu_limits = [max_gpu_memory_gib] * cuda_device_count
    return {
        **{
            device_index: f"{gpu_limits[device_index]}GiB"
            for device_index in range(cuda_device_count)
        },
        "cpu": f"{max_cpu_memory_gib}GiB",
    }


def _auto_offload_device_map(
    max_gpu_memory_gib: int | float | list[int | float],
) -> str:
    return "sequential" if isinstance(max_gpu_memory_gib, list) else "auto"


def _legacy_default_rope_parameters(
    config: Any,
    device: Any = None,
    seq_len: int | None = None,
    layer_type: str | None = None,
) -> tuple[Any, float]:
    del seq_len, layer_type
    import torch

    parameters = getattr(config, "rope_parameters", None) or {}
    base = float(parameters.get("rope_theta", getattr(config, "rope_theta", 10000.0)))
    head_dim = int(
        getattr(config, "head_dim", None)
        or int(config.hidden_size) // int(config.num_attention_heads)
    )
    partial = float(parameters.get("partial_rotary_factor", 1.0))
    dimension = int(head_dim * partial)
    inv_freq = 1.0 / (
        base
        ** (
            torch.arange(0, dimension, 2, dtype=torch.int64)
            .to(device=device, dtype=torch.float)
            / dimension
        )
    )
    return inv_freq, 1.0


def _patch_glm_placeholder_mask(model: Any, torch: Any) -> None:
    from types import MethodType

    def get_placeholder_mask(
        glm_model: Any,
        input_ids: Any,
        inputs_embeds: Any,
        image_features: Any = None,
        video_features: Any = None,
    ) -> tuple[Any, Any]:
        if input_ids is None:
            image_token = glm_model.get_input_embeddings()(
                torch.full(
                    (),
                    glm_model.config.image_token_id,
                    dtype=torch.long,
                    device=inputs_embeds.device,
                )
            )
            video_token = glm_model.get_input_embeddings()(
                torch.full(
                    (),
                    glm_model.config.video_token_id,
                    dtype=torch.long,
                    device=inputs_embeds.device,
                )
            )
            image_mask = (inputs_embeds == image_token).all(-1)
            video_mask = (inputs_embeds == video_token).all(-1)
        else:
            image_mask = input_ids == glm_model.config.image_token_id
            video_mask = input_ids == glm_model.config.video_token_id
        if image_features is not None and int(image_mask.sum()) != int(image_features.shape[0]):
            raise ValueError(
                "Image features and image tokens do not match: "
                f"{int(image_mask.sum())} != {int(image_features.shape[0])}"
            )
        if video_features is not None and int(video_mask.sum()) != int(video_features.shape[0]):
            raise ValueError(
                "Video features and video tokens do not match: "
                f"{int(video_mask.sum())} != {int(video_features.shape[0])}"
            )
        return (
            image_mask.unsqueeze(-1).to(inputs_embeds.device),
            video_mask.unsqueeze(-1).to(inputs_embeds.device),
        )

    model.model.get_placeholder_mask = MethodType(get_placeholder_mask, model.model)


def _extract_features_in_chunks(
    extract_feature: Any,
    pixel_values: Any,
    *,
    batch_size: int,
    torch: Any,
) -> Any:
    if batch_size < 1:
        raise ValueError("InternVL vision batch size must be positive")
    if len(pixel_values) <= batch_size:
        return extract_feature(pixel_values)
    features = [
        extract_feature(pixel_values[start : start + batch_size])
        for start in range(0, len(pixel_values), batch_size)
    ]
    return torch.cat(features, dim=0)


def _extract_hf_internvl_features_in_chunks(
    get_image_features: Any,
    pixel_values: Any,
    *args: Any,
    batch_size: int,
    torch: Any,
    **kwargs: Any,
) -> Any:
    if batch_size < 1:
        raise ValueError("Hugging Face InternVL vision batch size must be positive")
    if len(pixel_values) <= batch_size:
        return get_image_features(pixel_values, *args, **kwargs)
    outputs = []
    for start in range(0, len(pixel_values), batch_size):
        output = get_image_features(
            pixel_values[start : start + batch_size], *args, **kwargs
        )
        outputs.append(output)
    if not hasattr(outputs[0], "pooler_output"):
        return torch.cat(outputs, dim=0)
    result = outputs[-1]
    result.pooler_output = torch.cat(
        [output.pooler_output for output in outputs], dim=0
    )
    return result


def _enable_standard_vision_chunking(
    model: Any,
    *,
    batch_size: int,
    torch: Any,
) -> None:
    feature_owner = model.model
    original_get_image_features = feature_owner.get_image_features

    @wraps(original_get_image_features)
    def chunked_get_image_features(
        pixel_values: Any, *args: Any, **kwargs: Any
    ) -> Any:
        output = _extract_hf_internvl_features_in_chunks(
            original_get_image_features,
            pixel_values,
            *args,
            batch_size=batch_size,
            torch=torch,
            **kwargs,
        )
        torch.cuda.empty_cache()
        return output

    feature_owner.get_image_features = chunked_get_image_features


def _chunk_tokenwise_forward(forward: Any, *, chunk_size: int, torch: Any) -> Any:
    if chunk_size < 1:
        raise ValueError("Tokenwise forward chunk size must be positive")

    @wraps(forward)
    def chunked(hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
        token_count = int(hidden_states.shape[-2])
        if token_count <= chunk_size:
            return forward(hidden_states, *args, **kwargs)
        outputs = [
            forward(hidden_states[..., start : start + chunk_size, :], *args, **kwargs)
            for start in range(0, token_count, chunk_size)
        ]
        return torch.cat(outputs, dim=-2)

    return chunked


def _internvl_num_image_tokens(
    *,
    image_size: int,
    patch_size: int,
    downsample_ratio: float,
) -> int:
    if image_size % patch_size:
        raise ValueError(
            "InternVL image size must be divisible by the vision patch size "
            f"({patch_size})"
        )
    downsampled_grid = image_size / patch_size * downsample_ratio
    if not downsampled_grid.is_integer():
        raise ValueError(
            "InternVL image size produces a fractional downsampled patch grid"
        )
    return int(downsampled_grid**2)


def _build_messages(repo_root: Path, request: ModelRequest) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    for media in request.media:
        mime_type = str(media["mime_type"])
        if not mime_type.startswith(("image/", "video/")):
            raise AdapterError(
                f"Unsupported local media type: {mime_type}",
                code="unsupported_media_type",
                retryable=False,
            )
        path = _resolve_media_path(repo_root, str(media["path"]))
        if not path.is_file():
            raise AdapterError(
                f"Compiled media file does not exist: {path}",
                code="media_missing",
                retryable=False,
            )
        is_video = mime_type.startswith("video/")
        label = (
            "Video file" if is_video and request.language == "en" else
            "视频文件" if is_video else
            "Image file" if request.language == "en" else
            "图像文件"
        )
        separator = ":" if request.language == "en" else "："
        content.append(
            {"type": "text", "text": f"{label} {media['upload_name']}{separator}"}
        )
        content.append(
            {"type": "video", "video": str(path)}
            if is_video
            else {"type": "image", "image": str(path)}
        )
    content.append({"type": "text", "text": request.prompt})
    return [{"role": "user", "content": content}]


def _build_adapter_payload(
    repo_root: Path,
    request: ModelRequest,
    architecture: str,
) -> dict[str, Any]:
    """Build the exact benchmark-layer payload consumed by each adapter branch."""

    if architecture not in SUPPORTED_ARCHITECTURES:
        raise AdapterError(
            f"Unsupported local model architecture: {architecture}",
            code="unsupported_architecture",
            retryable=False,
        )
    if architecture not in NATIVE_VIDEO_ARCHITECTURES and any(
        str(media.get("mime_type", "")).startswith("video/") for media in request.media
    ):
        raise AdapterError(
            f"{architecture} does not support native video media in this adapter",
            code="unsupported_video_architecture",
            retryable=False,
        )
    if architecture == "InternVLChatModel":
        return {
            "kind": "internvl_chat_prompt",
            "roles": ["user"],
            "prompt": _build_placeholder_prompt(request, placeholder="<image>"),
        }
    if architecture == "LlavaQwen2ForCausalLM":
        prompt = _build_placeholder_prompt(request, placeholder="<image>")
        return {
            "kind": "huatuo_chat_prompt",
            "roles": ["user"],
            "prompt": f"<|user|>\n{prompt.strip()}\n<|assistant|>\n",
        }
    if architecture == "LlavaMistralForCausalLM":
        prompt = _build_placeholder_prompt(request, placeholder="<image>")
        return {
            "kind": "llava_med_chat_prompt",
            "roles": ["user"],
            "prompt": f"<s>[INST] {prompt.strip()} [/INST]",
        }
    return {
        "kind": "processor_messages",
        "roles": ["user"],
        "messages": _build_messages(repo_root, request),
    }


def _build_qwen_messages(repo_root: Path, request: ModelRequest) -> list[dict[str, Any]]:
    """Backward-compatible name used by the existing adapter tests."""
    return _build_messages(repo_root, request)


def _load_images(repo_root: Path, request: ModelRequest) -> list[Any]:
    try:
        from PIL import Image
    except ImportError as error:
        raise AdapterError(
            f"Pillow is required for local image inputs: {error}",
            code="missing_local_inference_dependency",
            retryable=False,
        ) from error
    images = []
    for media in request.media:
        mime_type = str(media["mime_type"])
        if not mime_type.startswith("image/"):
            raise AdapterError(
                f"Unsupported local media type: {mime_type}",
                code="unsupported_media_type",
                retryable=False,
            )
        path = _resolve_media_path(repo_root, str(media["path"]))
        if not path.is_file():
            raise AdapterError(
                f"Compiled media file does not exist: {path}",
                code="media_missing",
                retryable=False,
            )
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return images


def _minicpm_media(
    repo_root: Path,
    request: ModelRequest,
    *,
    sample_fps: float = 3.0,
    max_frames: int = 180,
    max_packing: int = 3,
    time_scale: float = 0.1,
) -> tuple[list[Any], list[list[int]] | None]:
    video_media = [
        media
        for media in request.media
        if str(media.get("mime_type", "")).startswith("video/")
    ]
    if not video_media:
        return _load_images(repo_root, request), None
    if len(video_media) != 1 or request.media[0] is not video_media[0]:
        raise AdapterError(
            "MiniCPMV native-video requests require one leading video",
            code="unsupported_media_layout",
            retryable=False,
        )
    try:
        from PIL import Image
        import decord
    except ImportError as error:
        raise AdapterError(
            f"MiniCPMV video dependencies are missing: {error}",
            code="missing_local_inference_dependency",
            retryable=False,
        ) from error
    path = _resolve_media_path(repo_root, str(video_media[0]["path"]))
    try:
        video = decord.VideoReader(str(path), ctx=decord.cpu(0), num_threads=1)
        frame_count = len(video)
        fps = float(video.get_avg_fps() or 0.0)
    except Exception as error:
        raise AdapterError(
            f"MiniCPMV could not decode video metadata: {path}: {error}",
            code="video_decode_failed",
            retryable=False,
        ) from error
    if frame_count < 1 or fps <= 0:
        raise AdapterError(
            f"MiniCPMV could not decode video metadata: {path}",
            code="video_decode_failed",
            retryable=False,
        )
    indices, packing = _minicpm_frame_plan(
        frame_count=frame_count,
        fps=fps,
        sample_fps=sample_fps,
        max_frames=max_frames,
        max_packing=max_packing,
    )
    try:
        frames = video.get_batch(indices).asnumpy()
    except Exception as error:
        raise AdapterError(
            f"MiniCPMV could not decode sampled video frames: {path}: {error}",
            code="video_decode_failed",
            retryable=False,
        ) from error
    images = [Image.fromarray(frame).convert("RGB") for frame in frames]
    temporal = [int(round((index / fps) / time_scale)) for index in indices]
    temporal_groups = [
        temporal[start : start + packing]
        for start in range(0, len(temporal), packing)
    ]
    static_media = [
        media
        for media in request.media[1:]
        if str(media.get("mime_type", "")).startswith("image/")
    ]
    if len(static_media) != len(request.media) - 1:
        raise AdapterError(
            "MiniCPMV only supports images after the leading video",
            code="unsupported_media_layout",
            retryable=False,
        )
    static_request = ModelRequest(
        item_id=request.item_id,
        prompt=request.prompt,
        allowed_choice_ids=request.allowed_choice_ids,
        media=tuple(static_media),
        language=request.language,
        decoding_policy=request.decoding_policy,
    )
    static_images = _load_images(repo_root, static_request)
    images.extend(static_images)
    temporal_groups.extend([[-1] for _ in static_images])
    return images, temporal_groups


def _minicpm_frame_plan(
    *,
    frame_count: int,
    fps: float,
    sample_fps: float = 3.0,
    max_frames: int = 180,
    max_packing: int = 3,
) -> tuple[list[int], int]:
    if frame_count < 1 or fps <= 0 or sample_fps <= 0:
        raise ValueError("Video frame count and frame rates must be positive")
    if max_frames < 1 or max_packing < 1:
        raise ValueError("MiniCPMV frame and packing limits must be positive")
    duration = frame_count / fps
    if sample_fps * int(duration) <= max_frames:
        packing = 1
        selected = round(min(sample_fps, round(fps)) * min(max_frames, duration))
    else:
        packing = min(max_packing, math.ceil(duration * sample_fps / max_frames))
        selected = round(min(duration * sample_fps, max_frames * max_packing))
    selected = max(1, min(frame_count, selected))
    gap = frame_count / selected
    indices = [min(frame_count - 1, int(index * gap + gap / 2)) for index in range(selected)]
    return indices, packing


def _build_placeholder_prompt(request: ModelRequest, *, placeholder: str) -> str:
    label = "Image file" if request.language == "en" else "图像文件"
    separator = ":" if request.language == "en" else "："
    media_lines = [
        f"{label} {media['upload_name']}{separator}{placeholder}"
        for media in request.media
    ]
    return "\n".join([*media_lines, request.prompt])


def _internvl_pixel_values(
    images: list[Any],
    torch: Any,
    *,
    image_size: int = 448,
) -> Any | None:
    if not images:
        return None
    try:
        import torchvision.transforms as transforms
        from torchvision.transforms.functional import InterpolationMode
    except ImportError as error:
        raise AdapterError(
            f"torchvision is required for InternVL image inputs: {error}",
            code="missing_local_inference_dependency",
            retryable=False,
        ) from error
    transform = transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )
    return torch.stack([transform(image) for image in images])


def _huatuo_pixel_values(images: list[Any], processor: Any, torch: Any) -> Any | None:
    if not images:
        return None
    from PIL import Image

    background = tuple(int(value * 255) for value in processor.image_mean)
    tensors = []
    for image in images:
        width, height = image.size
        if width != height:
            edge = max(width, height)
            square = Image.new(image.mode, (edge, edge), background)
            square.paste(image, ((edge - width) // 2, (edge - height) // 2))
            image = square
        tensors.append(processor.preprocess(image, return_tensors="pt")["pixel_values"][0])
    return torch.stack(tensors)


def _huatuo_tokenizer_image_token(
    prompt: str,
    tokenizer: Any,
    *,
    image_token_index: int,
    torch: Any,
) -> Any:
    chunks = [
        tokenizer(chunk, add_special_tokens=False).input_ids
        for chunk in prompt.split("<image>")
    ]
    input_ids: list[int] = []
    for index, chunk in enumerate(chunks):
        if index:
            input_ids.append(image_token_index)
        input_ids.extend(chunk)
    return torch.tensor(input_ids, dtype=torch.long)


def _resolve_media_path(repo_root: Path, value: str) -> Path:
    path = Path(value)
    resolved = (path if path.is_absolute() else repo_root / path).resolve()
    try:
        resolved.relative_to(repo_root.resolve())
    except ValueError as error:
        raise AdapterError(
            f"Compiled media path escapes the repository: {value}",
            code="invalid_media_path",
            retryable=False,
        ) from error
    return resolved


def _optional_string(value: Any) -> str | None:
    return None if value is None else str(value)
