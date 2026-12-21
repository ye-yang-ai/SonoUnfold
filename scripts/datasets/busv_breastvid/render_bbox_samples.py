"""Render deterministic BUSV bbox samples without modifying source frames."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Sample:
    split: str
    annotation_id: int
    kind: str


SAMPLES = (
    Sample("train", 1, "valid"),
    Sample("train", 649, "valid"),
    Sample("train", 850, "valid"),
    Sample("val", 312, "valid"),
    Sample("val", 897, "valid"),
    Sample("train", 198, "repaired"),
    Sample("train", 17402, "repaired"),
    Sample("val", 2854, "repaired"),
    Sample("val", 37, "repaired"),
    Sample("train", 828, "repaired"),
)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        Path("C:/Windows/Fonts/consola.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    ):
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _fit_font(text: str, max_width: int, max_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    for size in range(max_size, 7, -1):
        font = _font(size)
        if probe.textbbox((0, 0), text, font=font)[2] <= max_width:
            return font
    return _font(8)


def _normalize_bbox(
    bbox: list[int | float], image_size: tuple[int, int]
) -> list[float] | None:
    x, y, width, height = (float(value) for value in bbox)
    left, right = sorted((x, x + width))
    top, bottom = sorted((y, y + height))
    image_width, image_height = image_size
    left = max(0.0, min(float(image_width), left))
    right = max(0.0, min(float(image_width), right))
    top = max(0.0, min(float(image_height), top))
    bottom = max(0.0, min(float(image_height), bottom))
    if right <= left or bottom <= top:
        return None
    return [left, top, right - left, bottom - top]


def _fmt_bbox(bbox: list[int | float]) -> str:
    return "[" + ", ".join(f"{value:g}" for value in bbox) + "]"


def _load_split(source_manifest_root: Path, split: str) -> dict[str, Any]:
    filename = (
        "imagenet_vid_train_15frames.json"
        if split == "train"
        else "imagenet_vid_val.json"
    )
    with (source_manifest_root / filename).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _render_sample(
    dataset_root: Path,
    payload: dict[str, Any],
    sample: Sample,
    output_dir: Path,
    ordinal: int,
) -> tuple[Path, dict[str, Any]]:
    annotations = {int(row["id"]): row for row in payload["annotations"]}
    images = {int(row["id"]): row for row in payload["images"]}
    videos = {int(row["id"]): row for row in payload["videos"]}
    annotation = annotations[sample.annotation_id]
    image_record = images[int(annotation["image_id"])]
    video = videos[int(annotation["video_id"])]
    source_path = dataset_root / "rawframes" / Path(image_record["file_name"])

    raw_bbox = annotation["bbox"]
    normalized_bbox = _normalize_bbox(
        raw_bbox, (int(image_record["width"]), int(image_record["height"]))
    )
    if normalized_bbox is None:
        raise ValueError(f"Selected bbox cannot be normalized: {sample}")
    if sample.kind == "valid" and normalized_bbox != [float(value) for value in raw_bbox]:
        raise ValueError(f"Selected valid bbox unexpectedly changes: {sample}")
    if sample.kind == "repaired" and normalized_bbox == [float(value) for value in raw_bbox]:
        raise ValueError(f"Selected repaired bbox does not change: {sample}")

    with Image.open(source_path) as opened:
        frame = opened.convert("RGB")
    header_height = 92
    canvas = Image.new("RGB", (frame.width, frame.height + header_height), "#111418")
    canvas.paste(frame, (0, header_height))
    draw = ImageDraw.Draw(canvas)
    bbox_font = _font(max(15, min(22, frame.width // 28)))

    x, y, width, height = normalized_bbox
    line_width = max(4, frame.width // 120)
    draw.rectangle(
        (x, y + header_height, x + width, y + height + header_height),
        outline="#39ff70",
        width=line_width,
    )
    draw.text(
        (
            x + 5,
            max(
                header_height,
                y
                + header_height
                - (draw.textbbox((0, 0), f"bbox #{sample.annotation_id}", font=bbox_font)[3] + 5),
            ),
        ),
        f"bbox #{sample.annotation_id}",
        fill="#39ff70",
        font=bbox_font,
        stroke_width=2,
        stroke_fill="#111418",
    )

    sequence = str(video["name"])
    frame_index = int(image_record["frame_id"])
    title = f"{sample.kind.upper()} | {sample.split} | {sequence} | frame {frame_index:06d}"
    title_font = _fit_font(title, frame.width - 24, 20)
    draw.text(
        (12, 9),
        title,
        fill="#ffffff",
        font=title_font,
    )
    if sample.kind == "repaired":
        detail = f"raw {_fmt_bbox(raw_bbox)}  ->  fixed {_fmt_bbox(normalized_bbox)}"
    else:
        detail = f"original bbox {_fmt_bbox(raw_bbox)}"
    detail_font = _fit_font(detail, frame.width - 24, 17)
    draw.text((12, 51), detail, fill="#c9d1d9", font=detail_font)

    filename = f"{ordinal:02d}_{sample.kind}_{sample.split}_ann_{sample.annotation_id}.png"
    output_path = output_dir / filename
    canvas.save(output_path, format="PNG")
    return output_path, {
        "kind": sample.kind,
        "split": sample.split,
        "annotation_id": sample.annotation_id,
        "source_sequence": sequence,
        "source_frame_index": frame_index,
        "source_path": source_path.as_posix(),
        "raw_bbox": raw_bbox,
        "rendered_bbox": normalized_bbox,
        "output_path": output_path.as_posix(),
    }


def _contact_sheet(
    paths: list[Path], output_path: Path, title: str
) -> None:
    tile_width = 420
    tile_height = 470
    title_height = 58
    columns = 3
    rows = 2
    sheet = Image.new(
        "RGB", (columns * tile_width, title_height + rows * tile_height), "#0d1117"
    )
    draw = ImageDraw.Draw(sheet)
    draw.text((18, 13), title, fill="#ffffff", font=_font(28))
    for index, path in enumerate(paths):
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        image.thumbnail((tile_width - 20, tile_height - 20), Image.Resampling.LANCZOS)
        x = (index % columns) * tile_width + (tile_width - image.width) // 2
        y = title_height + (index // columns) * tile_height + 10
        sheet.paste(image, (x, y))
    sheet.save(output_path, format="PNG")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    dataset_root = repo_root / "Ultrasound video dataset" / "BUSV"
    source_manifest_root = repo_root / "data" / "sources" / "busv_breastvid"
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        split: _load_split(source_manifest_root, split) for split in {row.split for row in SAMPLES}
    }
    records: list[dict[str, Any]] = []
    rendered: dict[str, list[Path]] = {"valid": [], "repaired": []}
    for ordinal, sample in enumerate(SAMPLES, start=1):
        path, record = _render_sample(
            dataset_root, payloads[sample.split], sample, output_dir, ordinal
        )
        rendered[sample.kind].append(path)
        records.append(record)

    _contact_sheet(
        rendered["valid"], output_dir / "contact_sheet_valid_5.png", "BUSV: 5 original valid bboxes"
    )
    _contact_sheet(
        rendered["repaired"], output_dir / "contact_sheet_repaired_5.png", "BUSV: 5 normalized bboxes"
    )
    with (output_dir / "samples.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"output_dir": str(output_dir), "samples": len(records)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
