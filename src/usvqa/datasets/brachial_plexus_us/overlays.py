"""Deterministic overlay assets for Brachial Plexus US QA."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from .evidence import MASK_BINARIZATION_THRESHOLD


TARGET_COLOR = (255, 214, 10, 92)
NEEDLE_COLOR = (0, 210, 225, 118)
TIP_COLOR = (238, 55, 66, 255)
TAIL_COLOR = (40, 105, 220, 255)


def _seed(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:16], 16)


def _mask(path: Path) -> Image.Image:
    with Image.open(path) as source:
        return source.convert("L").point(
            lambda value: 255 if value >= MASK_BINARIZATION_THRESHOLD else 0
        )


def _shift(mask: Image.Image, dx: int, dy: int) -> Image.Image:
    result = Image.new("L", mask.size, 0)
    result.paste(mask, (dx, dy))
    return result


def _scale_center(mask: Image.Image, factor: float) -> Image.Image:
    width, height = mask.size
    resized = mask.resize((max(1, round(width * factor)), max(1, round(height * factor))), Image.Resampling.NEAREST)
    result = Image.new("L", mask.size, 0)
    result.paste(resized, ((width - resized.width) // 2, (height - resized.height) // 2))
    return result


def _color_mask(base: Image.Image, mask: Image.Image, color: tuple[int, int, int, int]) -> Image.Image:
    layer = Image.new("RGBA", base.size, color)
    alpha = mask.point(lambda value: round(value * color[3] / 255))
    layer.putalpha(alpha)
    return Image.alpha_composite(base.convert("RGBA"), layer)


def _draw_joint(
    base: Image.Image,
    target: Image.Image,
    needle: Image.Image,
    tip: list[float],
    tail: list[float],
    *,
    swap_endpoints: bool = False,
) -> Image.Image:
    result = _color_mask(base, target, TARGET_COLOR)
    result = _color_mask(result, needle, NEEDLE_COLOR)
    draw = ImageDraw.Draw(result)
    radius = max(4, round(min(base.size) * 0.012))
    tip_color, tail_color = (TAIL_COLOR, TIP_COLOR) if swap_endpoints else (TIP_COLOR, TAIL_COLOR)
    for point, color in ((tip, tip_color), (tail, tail_color)):
        x, y = float(point[0]), float(point[1])
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=(255, 255, 255, 255), width=2)
    return result.convert("RGB")


def _write_set(
    *,
    repo_root: Path,
    output_dir: Path,
    variants: list[tuple[str, Image.Image]],
    seed_key: str,
) -> tuple[dict[str, str], str, dict[str, str]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    correct = next(item for item in variants if item[0] == "correct")
    hard_negative = next(item for item in reversed(variants) if item[0] != "correct")
    variants = [correct, hard_negative]
    random.Random(_seed(seed_key)).shuffle(variants)
    paths: dict[str, str] = {}
    variant_by_choice: dict[str, str] = {}
    correct_choice = ""
    for choice, (variant, image) in zip(("A", "B"), variants):
        path = output_dir / f"{choice}.png"
        image.save(path, format="PNG", compress_level=3)
        paths[choice] = path.resolve().relative_to(repo_root.resolve()).as_posix()
        variant_by_choice[choice] = variant
        if variant == "correct":
            correct_choice = choice
    if not correct_choice:
        raise ValueError("Overlay set has no correct variant")
    return paths, correct_choice, variant_by_choice


def generate_target_overlay_set(
    *,
    repo_root: Path,
    overlay_set_id: str,
    frame_path: Path,
    target_mask_path: Path,
    output_dir: Path,
    seed_key: str,
) -> tuple[dict[str, str], str, dict[str, str]]:
    with Image.open(frame_path) as source:
        base = source.convert("RGB")
    target = _mask(target_mask_path)
    if target.size != base.size or target.getbbox() is None:
        raise ValueError(f"Target mask is empty or misaligned: {target_mask_path}")
    dx = max(8, round(base.width * 0.12))
    dy = max(8, round(base.height * 0.10))
    variants = [
        ("correct", _color_mask(base, target, TARGET_COLOR).convert("RGB")),
        ("target_shifted", _color_mask(base, _shift(target, dx, -dy), TARGET_COLOR).convert("RGB")),
        ("target_mirrored", _color_mask(base, ImageOps.mirror(target), TARGET_COLOR).convert("RGB")),
        ("target_scaled", _color_mask(base, _scale_center(target, 0.65), TARGET_COLOR).convert("RGB")),
    ]
    return _write_set(repo_root=repo_root, output_dir=output_dir, variants=variants, seed_key=seed_key)


def generate_joint_overlay_set(
    *,
    repo_root: Path,
    overlay_set_id: str,
    frame_path: Path,
    target_mask_path: Path,
    needle_mask_path: Path,
    tip_xy: list[float],
    tail_xy: list[float],
    output_dir: Path,
    seed_key: str,
) -> tuple[dict[str, str], str, dict[str, str]]:
    with Image.open(frame_path) as source:
        base = source.convert("RGB")
    target = _mask(target_mask_path)
    needle = _mask(needle_mask_path)
    if target.size != base.size or needle.size != base.size or target.getbbox() is None or needle.getbbox() is None:
        raise ValueError("Joint overlay requires aligned, nonempty target and needle masks")
    dx = max(8, round(base.width * 0.10))
    dy = max(8, round(base.height * 0.08))
    shifted_needle = _shift(needle, -dx, dy)
    shifted_tip = [float(tip_xy[0]) - dx, float(tip_xy[1]) + dy]
    shifted_tail = [float(tail_xy[0]) - dx, float(tail_xy[1]) + dy]
    variants = [
        ("correct", _draw_joint(base, target, needle, tip_xy, tail_xy)),
        ("target_shifted", _draw_joint(base, _shift(target, dx, -dy), needle, tip_xy, tail_xy)),
        ("needle_shifted", _draw_joint(base, target, shifted_needle, shifted_tip, shifted_tail)),
        ("tip_tail_swapped", _draw_joint(base, target, needle, tip_xy, tail_xy, swap_endpoints=True)),
    ]
    return _write_set(repo_root=repo_root, output_dir=output_dir, variants=variants, seed_key=seed_key)


def generate_future_candidate_set(
    *,
    repo_root: Path,
    candidate_set_id: str,
    correct_frame_path: Path,
    negative_frame_paths: list[Path],
    output_dir: Path,
    seed_key: str,
) -> tuple[dict[str, str], str, dict[str, str]]:
    if len(negative_frame_paths) != 1:
        raise ValueError("Future candidate sets require one same-video negative")
    with Image.open(correct_frame_path) as source:
        correct = source.convert("RGB")
    variants: list[tuple[str, Image.Image]] = [("correct", correct)]
    for index, path in enumerate(negative_frame_paths, 1):
        with Image.open(path) as source:
            image = ImageOps.fit(source.convert("RGB"), correct.size, method=Image.Resampling.LANCZOS)
        variants.append((f"hard_negative_{index}", image))
    return _write_set(repo_root=repo_root, output_dir=output_dir, variants=variants, seed_key=seed_key)


def asset_row(
    *,
    overlay_set_id: str,
    video_id: str,
    frame: int,
    asset_type: str,
    reference_asset: str | None,
    source_evidence_ids: list[str],
    correct_choice: str,
    variant_by_choice: dict[str, str],
    negative_video_ids: list[str] | None = None,
    negative_frame_indices: list[int] | None = None,
    candidate_source_policy: str | None = None,
) -> dict[str, Any]:
    row = {
        "overlay_set_id": overlay_set_id,
        "video_id": video_id,
        "frame": frame,
        "asset_type": asset_type,
        "reference_asset": reference_asset,
        "source_evidence_ids": source_evidence_ids,
        "generator_version": "brachial_overlay_v2_threshold128_reference_frame",
        "correct_choice": correct_choice,
        "variant_by_choice": variant_by_choice,
        "validation_status": "passed",
    }
    if negative_video_ids is not None or negative_frame_indices is not None:
        if (
            negative_video_ids is None
            or len(negative_video_ids) != 1
            or negative_frame_indices is None
            or len(negative_frame_indices) != 1
            or negative_video_ids != [video_id]
            or candidate_source_policy not in {
                "same_video_pre_query_non_history_non_target",
                "same_video_non_history_non_target_fallback",
            }
        ):
            raise ValueError("P4 W3 requires one audited same-video distractor")
        row.update(
            {
                "negative_video_ids": negative_video_ids,
                "negative_frame_indices": negative_frame_indices,
                "candidate_source_policy": candidate_source_policy,
            }
        )
    return row
