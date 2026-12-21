from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from usvqa.models.base import AdapterError, AdapterResponse, ModelRequest
from usvqa.models.providers import local_transformers
from usvqa.models.providers.local_transformers import (
    LocalTransformersAdapter,
    LAST_TOKEN_LOGITS_ARCHITECTURES,
    NATIVE_VIDEO_ARCHITECTURES,
    STANDARD_ATTENTION_IMPLEMENTATIONS,
    SUPPORTED_ARCHITECTURES,
    TOKENWISE_MLP_CHUNK_ARCHITECTURES,
    _auto_offload_device_map,
    _auto_offload_max_memory,
    _build_placeholder_prompt,
    _build_qwen_messages,
    _checkpoint_architectures,
    _chunk_tokenwise_forward,
    _configure_image_processor_max_pixels,
    _enable_cuda_expandable_segments,
    _enable_standard_vision_chunking,
    _extract_features_in_chunks,
    _extract_hf_internvl_features_in_chunks,
    _internvl_num_image_tokens,
    _load_embedded_llava_vision_weights,
    _minicpm_frame_plan,
    _patch_lm_head_to_last_token,
    _standard_processor_options,
)


def test_load_embedded_llava_vision_weights_requires_checkpoint_index(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="sharded checkpoint index"):
        _load_embedded_llava_vision_weights(
            model_path=tmp_path,
            vision_model=SimpleNamespace(),
        )


def test_local_adapter_architecture_allowlist_covers_supported_models() -> None:
    assert SUPPORTED_ARCHITECTURES == {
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


def test_native_video_architecture_allowlist_is_explicit() -> None:
    assert NATIVE_VIDEO_ARCHITECTURES == {
        "Qwen2_5_VLForConditionalGeneration",
        "Qwen3VLForConditionalGeneration",
        "Qwen3VLMoeForConditionalGeneration",
        "LLaVAOneVision1_5_ForConditionalGeneration",
        "Glm4vForConditionalGeneration",
        "MiniCPMV",
    }


def test_long_prefix_standard_models_project_only_last_token_logits() -> None:
    assert LAST_TOKEN_LOGITS_ARCHITECTURES == {
        "Gemma3ForConditionalGeneration",
        "InternVLForConditionalGeneration",
    }


def test_standard_attention_implementation_allowlist_supports_block_masks() -> None:
    assert STANDARD_ATTENTION_IMPLEMENTATIONS == {
        "eager",
        "sdpa",
        "flex_attention",
    }


def test_cuda_expandable_segments_preserves_other_allocator_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "PYTORCH_CUDA_ALLOC_CONF",
        "max_split_size_mb:128,expandable_segments:False",
    )

    _enable_cuda_expandable_segments()

    assert (
        local_transformers.os.environ["PYTORCH_CUDA_ALLOC_CONF"]
        == "max_split_size_mb:128,expandable_segments:True"
    )


def test_tokenwise_mlp_chunking_covers_long_prefix_standard_models() -> None:
    assert TOKENWISE_MLP_CHUNK_ARCHITECTURES == {
        "Gemma3ForConditionalGeneration",
        "InternVLForConditionalGeneration",
    }


def test_qwen_processor_options_freeze_reference_per_frame_pixel_cap() -> None:
    assert _standard_processor_options(
        "Qwen3VLForConditionalGeneration", qwen_cap_pixels_per_frame=True
    ) == {"cap_pixels_per_frame": True}
    assert (
        _standard_processor_options(
            "Gemma3ForConditionalGeneration", qwen_cap_pixels_per_frame=True
        )
        == {}
    )


def test_minicpm_frame_plan_preserves_order_and_caps_video() -> None:
    short_indices, short_packing = _minicpm_frame_plan(frame_count=300, fps=30.0)
    long_indices, long_packing = _minicpm_frame_plan(frame_count=18000, fps=30.0)

    assert short_packing == 1
    assert len(short_indices) == 30
    assert short_indices == sorted(short_indices)
    assert long_packing == 3
    assert len(long_indices) == 540
    assert long_indices == sorted(long_indices)


def test_checkpoint_architectures_uses_local_config(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        '{"architectures":["InternVLChatModel"]}', encoding="utf-8"
    )

    assert _checkpoint_architectures(tmp_path) == ["InternVLChatModel"]


def test_auto_offload_uses_every_visible_cuda_device() -> None:
    assert _auto_offload_max_memory(
        cuda_device_count=2,
        max_gpu_memory_gib=30,
        max_cpu_memory_gib=256,
    ) == {0: "30GiB", 1: "30GiB", "cpu": "256GiB"}


def test_auto_offload_accepts_per_device_limits() -> None:
    assert _auto_offload_max_memory(
        cuda_device_count=2,
        max_gpu_memory_gib=[40, 10],
        max_cpu_memory_gib=256,
    ) == {0: "40GiB", 1: "10GiB", "cpu": "256GiB"}


def test_auto_offload_uses_sequential_placement_for_per_device_limits() -> None:
    assert _auto_offload_device_map([40, 10]) == "sequential"
    assert _auto_offload_device_map(30) == "auto"


def test_auto_offload_rejects_mismatched_per_device_limits() -> None:
    with pytest.raises(ValueError, match="must match"):
        _auto_offload_max_memory(
            cuda_device_count=2,
            max_gpu_memory_gib=[40],
            max_cpu_memory_gib=256,
        )


def test_auto_offload_requires_a_visible_cuda_device() -> None:
    with pytest.raises(ValueError, match="at least one visible CUDA device"):
        _auto_offload_max_memory(
            cuda_device_count=0,
            max_gpu_memory_gib=30,
            max_cpu_memory_gib=256,
        )


def test_non_internvl_config_has_no_internvl_runtime_options() -> None:
    adapter = object.__new__(LocalTransformersAdapter)
    adapter.internvl_vision_batch_size = None
    adapter.internvl_llm_attention_implementation = None
    adapter.internvl_tokenizer_model_max_length = None
    adapter.internvl_image_size_configured = False

    assert adapter._has_internvl_runtime_options() is False


def test_generate_releases_cuda_cache_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    adapter = object.__new__(LocalTransformersAdapter)
    adapter._architecture = "InternVLChatModel"
    adapter.release_cuda_cache_after_request = True
    adapter._torch = SimpleNamespace(
        cuda=SimpleNamespace(empty_cache=lambda: calls.append("empty_cache"))
    )
    adapter._generate_internvl = lambda request: AdapterResponse(raw_response="No")
    monkeypatch.setattr(local_transformers.gc, "collect", lambda: calls.append("collect"))

    response = adapter.generate(
        ModelRequest(
            item_id="p3-step",
            prompt="gate",
            allowed_choice_ids=("No", "Yes"),
            media=(),
        )
    )

    assert response.raw_response == "No"
    assert calls == ["collect", "empty_cache"]


def test_legacy_lm_head_projects_only_last_token() -> None:
    torch = pytest.importorskip("torch")
    projected_lengths: list[int] = []

    class FakeHead:
        def forward(self, hidden_states):
            projected_lengths.append(int(hidden_states.shape[-2]))
            return hidden_states * 2

    model = SimpleNamespace(lm_head=FakeHead())
    hidden_states = torch.arange(30).reshape(1, 10, 3)

    _patch_lm_head_to_last_token(model)
    output = model.lm_head.forward(hidden_states)

    assert projected_lengths == [1]
    assert torch.equal(output, hidden_states[:, -1:, :] * 2)


def test_image_processor_pixel_cap_updates_runtime_resize_limit() -> None:
    image_processor = SimpleNamespace(
        max_pixels=3_240_000,
        size={"shortest_edge": 3_136, "longest_edge": 3_240_000},
    )
    processor = SimpleNamespace(image_processor=image_processor)

    _configure_image_processor_max_pixels(processor, max_pixels=50_176)

    assert image_processor.max_pixels == 50_176
    assert image_processor.size == {
        "shortest_edge": 3_136,
        "longest_edge": 50_176,
    }

    object_size = SimpleNamespace(shortest_edge=3_136, longest_edge=3_240_000)
    object_processor = SimpleNamespace(
        image_processor=SimpleNamespace(size=object_size)
    )
    _configure_image_processor_max_pixels(object_processor, max_pixels=50_176)
    assert object_size.longest_edge == 50_176


def test_internvl_feature_extraction_preserves_order_across_micro_batches() -> None:
    calls: list[list[int]] = []

    def extract_feature(chunk: list[int]) -> list[int]:
        calls.append(list(chunk))
        return [value * 10 for value in chunk]

    fake_torch = SimpleNamespace(
        cat=lambda chunks, dim: [value for chunk in chunks for value in chunk]
    )
    features = _extract_features_in_chunks(
        extract_feature,
        list(range(10)),
        batch_size=4,
        torch=fake_torch,
    )

    assert calls == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert features == [value * 10 for value in range(10)]


def test_llava_vision_chunking_preserves_order_across_micro_batches() -> None:
    calls: list[list[int]] = []
    adapter = object.__new__(LocalTransformersAdapter)
    adapter.llava_vision_batch_size = 4

    def encode_images(chunk: list[int]) -> list[int]:
        calls.append(list(chunk))
        return [value * 10 for value in chunk]

    adapter._model_impl = SimpleNamespace(encode_images=encode_images)
    fake_torch = SimpleNamespace(
        cat=lambda chunks, dim: [value for chunk in chunks for value in chunk]
    )

    adapter._enable_llava_vision_chunking(fake_torch)
    features = adapter._model_impl.encode_images(list(range(10)))

    assert calls == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert features == [value * 10 for value in range(10)]


def test_hf_internvl_feature_extraction_preserves_order_across_micro_batches() -> None:
    calls: list[list[int]] = []

    def get_image_features(chunk: list[int], *, marker: str):
        calls.append(list(chunk))
        return SimpleNamespace(pooler_output=[value * 10 for value in chunk], marker=marker)

    fake_torch = SimpleNamespace(
        cat=lambda chunks, dim: [value for chunk in chunks for value in chunk]
    )
    output = _extract_hf_internvl_features_in_chunks(
        get_image_features,
        list(range(10)),
        batch_size=4,
        torch=fake_torch,
        marker="kept",
    )

    assert calls == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert output.pooler_output == [value * 10 for value in range(10)]
    assert output.marker == "kept"


def test_hf_internvl_tensor_feature_extraction_preserves_order() -> None:
    calls: list[list[int]] = []

    def get_image_features(chunk: list[int]) -> list[int]:
        calls.append(list(chunk))
        return [value * 10 for value in chunk]

    fake_torch = SimpleNamespace(
        cat=lambda chunks, dim: [value for chunk in chunks for value in chunk]
    )
    output = _extract_hf_internvl_features_in_chunks(
        get_image_features,
        list(range(10)),
        batch_size=4,
        torch=fake_torch,
    )

    assert calls == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert output == [value * 10 for value in range(10)]


def test_standard_vision_chunking_wraps_nested_feature_owner() -> None:
    calls: list[list[int]] = []
    cache_calls: list[str] = []

    def get_image_features(chunk: list[int]) -> list[int]:
        calls.append(list(chunk))
        return [value * 10 for value in chunk]

    model = SimpleNamespace(
        model=SimpleNamespace(get_image_features=get_image_features)
    )
    fake_torch = SimpleNamespace(
        cat=lambda chunks, dim: [value for chunk in chunks for value in chunk],
        cuda=SimpleNamespace(empty_cache=lambda: cache_calls.append("empty_cache")),
    )

    _enable_standard_vision_chunking(model, batch_size=4, torch=fake_torch)
    output = model.model.get_image_features(list(range(10)))

    assert calls == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert output == [value * 10 for value in range(10)]
    assert cache_calls == ["empty_cache"]


def test_tokenwise_forward_chunking_preserves_order_and_shape() -> None:
    torch = pytest.importorskip("torch")
    calls: list[int] = []

    def forward(hidden_states):
        calls.append(int(hidden_states.shape[-2]))
        return hidden_states * 2

    chunked = _chunk_tokenwise_forward(forward, chunk_size=4, torch=torch)
    hidden_states = torch.arange(30).reshape(1, 10, 3)
    output = chunked(hidden_states)

    assert calls == [4, 4, 2]
    assert torch.equal(output, hidden_states * 2)


def test_internvl_image_size_keeps_placeholder_and_feature_counts_aligned() -> None:
    assert _internvl_num_image_tokens(
        image_size=448,
        patch_size=14,
        downsample_ratio=0.5,
    ) == 256
    assert _internvl_num_image_tokens(
        image_size=224,
        patch_size=14,
        downsample_ratio=0.5,
    ) == 64


def test_internvl_image_size_rejects_fractional_patch_grid() -> None:
    with pytest.raises(ValueError, match="divisible by the vision patch size"):
        _internvl_num_image_tokens(
            image_size=225,
            patch_size=14,
            downsample_ratio=0.5,
        )


def test_qwen_messages_preserve_media_order_and_labels(tmp_path: Path) -> None:
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    first.touch()
    second.touch()
    request = ModelRequest(
        item_id="item-1",
        prompt="question",
        allowed_choice_ids=("A", "B"),
        media=(
            _media("first.png", "frame_000.png", 0),
            _media("second.png", "choice_B.png", 1),
        ),
    )

    messages = _build_qwen_messages(tmp_path, request)

    assert messages == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "图像文件 frame_000.png："},
                {"type": "image", "image": str(first)},
                {"type": "text", "text": "图像文件 choice_B.png："},
                {"type": "image", "image": str(second)},
                {"type": "text", "text": "question"},
            ],
        }
    ]


def test_qwen_messages_support_text_only(tmp_path: Path) -> None:
    request = ModelRequest(
        item_id="item-1",
        prompt="question",
        allowed_choice_ids=("A", "B"),
        media=(),
    )

    assert _build_qwen_messages(tmp_path, request) == [
        {"role": "user", "content": [{"type": "text", "text": "question"}]}
    ]


def test_qwen_messages_use_english_media_labels(tmp_path: Path) -> None:
    image = tmp_path / "first.png"
    image.touch()
    request = ModelRequest(
        item_id="item-1",
        prompt="question",
        allowed_choice_ids=("A", "B"),
        media=(_media("first.png", "frame_000.png", 0),),
        language="en",
    )

    assert _build_qwen_messages(tmp_path, request) == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Image file frame_000.png:"},
                {"type": "image", "image": str(image)},
                {"type": "text", "text": "question"},
            ],
        }
    ]
    assert _build_placeholder_prompt(request, placeholder="<image>") == (
        "Image file frame_000.png:<image>\nquestion"
    )


def test_custom_model_prompt_preserves_media_order_and_labels(tmp_path: Path) -> None:
    request = ModelRequest(
        item_id="item-1",
        prompt="question",
        allowed_choice_ids=("A", "B"),
        media=(
            _media("first.png", "frame_000.png", 0),
            _media("second.png", "choice_B.png", 1),
        ),
    )

    assert _build_placeholder_prompt(request, placeholder="<image>") == (
        "图像文件 frame_000.png：<image>\n"
        "图像文件 choice_B.png：<image>\n"
        "question"
    )


def test_qwen_messages_reject_paths_outside_repository(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside.png"
    outside.touch()
    request = ModelRequest(
        item_id="item-1",
        prompt="question",
        allowed_choice_ids=("A", "B"),
        media=(_media(str(outside), "outside.png", 0),),
    )

    with pytest.raises(AdapterError, match="escapes the repository"):
        _build_qwen_messages(tmp_path, request)


def _media(path: str, upload_name: str, sequence_index: int) -> dict:
    return {
        "path": path,
        "upload_name": upload_name,
        "mime_type": "image/png",
        "sequence_index": sequence_index,
    }
