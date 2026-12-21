"""Deterministic landmark and mask overlay assets for IUGC2024 QA."""

from __future__ import annotations

import hashlib
import random
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


def prune_unreferenced_asset_dirs(
    repo_root: Path,
    assets_root: Path,
    keep_ids: set[str],
    *,
    expected_prefix: str,
) -> list[str]:
    """Remove generated asset-set directories not present in the current asset index."""
    repo_root = repo_root.resolve()
    assets_root = assets_root.resolve()
    assets_root.relative_to(repo_root)
    if not assets_root.exists():
        return []
    removed: list[str] = []
    for child in assets_root.iterdir():
        if not child.is_dir() or child.name in keep_ids:
            continue
        child.resolve().relative_to(assets_root)
        if not child.name.startswith(expected_prefix):
            raise ValueError(f"Refusing to prune unexpected directory: {child}")
        shutil.rmtree(child)
        removed.append(child.name)
    return sorted(removed)


def prune_unreferenced_overlay_dirs(repo_root: Path, assets_root: Path, keep_ids: set[str]) -> list[str]:
    """Backward-compatible wrapper for generated overlay sets."""
    return prune_unreferenced_asset_dirs(
        repo_root,
        assets_root,
        keep_ids,
        expected_prefix="os_",
    )


def _seed_int(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:8], 16)


def _point(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    try:
        row, col = int(float(value[0])), int(float(value[1]))
    except (TypeError, ValueError):
        return None
    return col, row


def _load_frame(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def _normalize_candidate_frame(path: Path, size: tuple[int, int] = (512, 512)) -> Image.Image:
    """Remove source metadata and letterbox a candidate without changing anatomy."""
    image = _load_frame(path)
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (0, 0, 0))
    left = (size[0] - image.width) // 2
    top = (size[1] - image.height) // 2
    canvas.paste(image, (left, top))
    return canvas


def _mask_rgba_image(mask: Image.Image, *, mode: str = "correct") -> Image.Image:
    mask = mask.convert("L")
    out = Image.new("RGBA", mask.size, (0, 0, 0, 0))
    # IUGC source masks use 127/255; the canonical migrated masks may use the
    # compact 7/8 labels.  Accept both encodings so overlays remain faithful.
    ps = mask.point(lambda value: 255 if value in {7, 127} else 0)
    head = mask.point(lambda value: 255 if value in {8, 255} else 0)
    if mode == "label_swapped":
        ps, head = head, ps
    elif mode == "partial_missing":
        head = Image.new("L", mask.size, 0)
    for region, color in ((ps, (255, 210, 50, 125)), (head, (40, 180, 255, 110))):
        layer = Image.new("RGBA", mask.size, color)
        layer.putalpha(region.point(lambda value: value * color[3] // 255))
        out = Image.alpha_composite(out, layer)
    return out


def _mask_rgba(mask_path: Path, *, mode: str = "correct") -> Image.Image:
    return _mask_rgba_image(Image.open(mask_path), mode=mode)


def _shift_mask(mask_path: Path, dx: int, dy: int) -> Image.Image:
    mask = Image.open(mask_path).convert("L")
    shifted = Image.new("L", mask.size, 0)
    shifted.paste(mask, (dx, dy))
    return _mask_rgba_image(shifted)


def _draw_landmarks(base: Image.Image, annotation: dict[str, Any], mode: str) -> Image.Image:
    image = base.copy()
    draw = ImageDraw.Draw(image, "RGBA")
    ps = [_point(p) for p in annotation.get("ps_points", [])]
    ps = [p for p in ps if p is not None]
    hsd = _point(annotation.get("hsd_point"))
    aop = _point(annotation.get("aop_tangency"))
    if mode == "semantic_swap":
        ps, hsd = ([hsd] if hsd else []), (ps[0] if ps else None)
    elif mode == "background":
        if hsd:
            hsd = (max(2, image.width - 8), max(2, image.height - 8))
    elif mode == "missing_aop":
        aop = None
    elif mode == "ps_on_head":
        if hsd:
            ps = [(hsd[0] + 8, hsd[1] + 8), (hsd[0] - 8, hsd[1] + 8)]

    def circle(point: tuple[int, int] | None, color: tuple[int, int, int, int], radius: int = 6) -> None:
        if point is None:
            return
        x, y = point
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=3)

    for point in ps:
        circle(point, (255, 210, 50, 255))
    circle(hsd, (40, 180, 255, 255))
    circle(aop, (255, 80, 80, 255))
    if len(ps) == 2:
        draw.line([ps[0], ps[1]], fill=(255, 210, 50, 230), width=2)
    if hsd and aop:
        draw.line([hsd, aop], fill=(255, 80, 80, 220), width=2)
    return image


def _draw_measurement_overlay(
    base: Image.Image,
    mask_path: Path,
    annotation: dict[str, Any],
    *,
    mask_mode: str = "correct",
    landmark_mode: str = "correct",
    shift_mask: bool = False,
) -> Image.Image:
    if shift_mask:
        mask_layer = _shift_mask(mask_path, max(2, base.width // 30), max(2, base.height // 30))
    else:
        mask_layer = _mask_rgba(mask_path, mode=mask_mode)
    masked = Image.alpha_composite(base.convert("RGBA"), mask_layer).convert("RGB")
    return _draw_landmarks(masked, annotation, landmark_mode)


def generate_overlay_set(
    *,
    repo_root: Path,
    overlay_set_id: str,
    frame_path: Path,
    mask_path: Path,
    annotation: dict[str, Any] | None,
    asset_type: str,
    output_dir: Path,
    seed_key: str | None = None,
    allow_external_output: bool = False,
) -> tuple[dict[str, str], str, dict[str, str]]:
    """Generate a deterministically shuffled correct/hard-negative pair."""
    output_dir.mkdir(parents=True, exist_ok=True)
    base = _load_frame(frame_path)
    if asset_type == "landmark_overlay":
        annotation = annotation or {}
        variants = [
            ("correct", _draw_landmarks(base, annotation, "correct")),
            ("landmark_semantic_swap", _draw_landmarks(base, annotation, "semantic_swap")),
            ("landmark_moved_to_background", _draw_landmarks(base, annotation, "background")),
            ("missing_aop_tangency", _draw_landmarks(base, annotation, "missing_aop")),
        ]
    elif asset_type == "mask_overlay":
        variants = [
            ("correct", Image.alpha_composite(base.convert("RGBA"), _mask_rgba(mask_path, mode="correct")).convert("RGB")),
            ("mask_shifted", Image.alpha_composite(base.convert("RGBA"), _shift_mask(mask_path, max(2, base.width // 30), max(2, base.height // 30))).convert("RGB")),
            ("mask_label_swapped", Image.alpha_composite(base.convert("RGBA"), _mask_rgba(mask_path, mode="label_swapped")).convert("RGB")),
            ("mask_partial_missing", Image.alpha_composite(base.convert("RGBA"), _mask_rgba(mask_path, mode="partial_missing")).convert("RGB")),
        ]
    elif asset_type == "measurement_overlay":
        annotation = annotation or {}
        variants = [
            ("correct", _draw_measurement_overlay(base, mask_path, annotation)),
            ("mask_shifted", _draw_measurement_overlay(base, mask_path, annotation, shift_mask=True)),
            (
                "landmark_semantic_swap",
                _draw_measurement_overlay(base, mask_path, annotation, landmark_mode="semantic_swap"),
            ),
            (
                "missing_aop_tangency",
                _draw_measurement_overlay(base, mask_path, annotation, landmark_mode="missing_aop"),
            ),
        ]
    else:
        raise ValueError(f"Unsupported asset_type: {asset_type}")
    variants = [variants[0], variants[1]]
    random.Random(_seed_int(seed_key or overlay_set_id)).shuffle(variants)
    paths: dict[str, str] = {}
    variant_by_choice: dict[str, str] = {}
    correct_choice = ""
    for key, (variant, image) in zip(("A", "B"), variants):
        path = output_dir / f"{key}.png"
        image.save(path, format="PNG")
        resolved_path = path.resolve()
        try:
            stored_path = resolved_path.relative_to(repo_root.resolve())
        except ValueError:
            if not allow_external_output:
                raise ValueError(
                    f"Generated overlay must be inside the repository: {resolved_path}"
                ) from None
            stored_path = resolved_path
        paths[key] = stored_path.as_posix()
        variant_by_choice[key] = variant
        if variant == "correct":
            correct_choice = key
    return paths, correct_choice, variant_by_choice


def generate_future_candidate_set(
    *,
    repo_root: Path,
    candidate_set_id: str,
    correct_frame_path: Path,
    negative_frame_paths: list[Path],
    output_dir: Path,
    seed_key: str | None = None,
) -> tuple[dict[str, str], str, dict[str, str]]:
    """Build a deterministic two-image P4 candidate set with one future target."""
    if len(negative_frame_paths) != 1:
        raise ValueError("P4 future candidate sets require one same-video negative")
    output_dir.mkdir(parents=True, exist_ok=True)
    variants = [("correct", _normalize_candidate_frame(correct_frame_path))]
    variants.extend(
        (f"hard_negative_{index}", _normalize_candidate_frame(path))
        for index, path in enumerate(negative_frame_paths, start=1)
    )
    random.Random(_seed_int(seed_key or candidate_set_id)).shuffle(variants)
    paths: dict[str, str] = {}
    variant_by_choice: dict[str, str] = {}
    correct_choice = ""
    for key, (variant, image) in zip(("A", "B"), variants):
        path = output_dir / f"{key}.png"
        image.save(path, format="PNG")
        paths[key] = path.resolve().relative_to(repo_root.resolve()).as_posix()
        variant_by_choice[key] = variant
        if variant == "correct":
            correct_choice = key
    return paths, correct_choice, variant_by_choice
