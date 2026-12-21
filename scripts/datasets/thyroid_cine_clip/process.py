"""Build a paired Thyroid cine-clip manifest and remove bottom labels.

The script keeps the source PNGs untouched.  It writes cleaned copies with the
same dimensions, plus JSONL/Excel manifests that preserve source-to-output
traceability.  OCR is optional: when pytesseract/Tesseract is unavailable the
manifest is still useful and marks rows for manual review.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

NAME_RE = re.compile(
    r"^(?P<export_index>\d+)_annot-(?P<annot_id>.+)__frame-(?P<frame_num>\d+)\.png$"
)
_RAPID_OCR: Any = None
DEFAULT_LABEL_OVERRIDES = Path(__file__).with_name("label_overrides.json")


def canonicalize_label(text: str | None) -> str | None:
    """Turn OCR output, including fused words, into a readable label."""
    if not text:
        return None
    value = re.sub(r"[^A-Z0-9/# -]+", "", text.upper())
    value = re.sub(r"\s+", "", value)
    patterns = [
        (r"LIMITEDVIEW", "LIMITED VIEW"),
        (r"PREBX", "PRE BX"),
        (r"SUP[/I-]+INF", "SUP-INF"),
        (r"SUPTINF", "SUP-INF"),
        (r"S[-/]INF", "SUP-INF"),
        (r"MID[-/]INF", "MID-INF"),
        (r"SUP[-/]INF", "SUP-INF"),
        (r"MED[-/]LAT", "MED-LAT"),
        (r"MEDZLAT", "MED-LAT"),
        (r"LAT[-/]MED", "LAT-MED"),
        (r"RIGHT", "RIGHT"),
        (r"LEFT", "LEFT"),
        (r"THYROID", "THYROID"),
        (r"ISTHMUS", "ISTHMUS"),
        (r"TRANS", "TRANS"),
        (r"LONG", "LONG"),
        (r"MED[-/]L", "MED-L"),
        (r"M[-/]L", "M-L"),
        (r"S[-/]I", "S-I"),
        (r"L[-/]M", "L-M"),
        (r"ISTH", "ISTH"),
        (r"SUP", "SUP"),
        (r"MID", "MID"),
        (r"MIID", "MID"),
        (r"INF", "INF"),
        (r"RT", "RT"),
        (r"LT", "LT"),
        (r"R\d+", None),
        (r"#?\d+", None),
    ]
    tokens: list[str] = []
    position = 0
    while position < len(value):
        if value[position] in "/-":
            position += 1
            continue
        for pattern, replacement in patterns:
            match = re.match(pattern, value[position:])
            if match:
                tokens.append(replacement or match.group(0))
                position += len(match.group(0))
                break
        else:
            # Keep an unknown run visible for review instead of silently dropping it.
            match = re.match(r"[A-Z0-9#]+", value[position:])
            if not match:
                position += 1
                continue
            tokens.append(match.group(0))
            position += len(match.group(0))
    return " ".join(tokens) or None


def parse_name(name: str) -> dict[str, Any]:
    match = NAME_RE.fullmatch(name)
    if match is None:
        raise ValueError(f"Unrecognized Thyroid frame name: {name}")
    return {
        "export_index": int(match.group("export_index")),
        "annot_id": match.group("annot_id"),
        "source_frame_index": int(match.group("frame_num")),
    }


def normalize_label(text: str | None) -> dict[str, Any]:
    """Map common acquisition-label tokens to stable fields."""
    if not text:
        return {
            "side": None,
            "plane": None,
            "organ": None,
            "region": None,
            "sweep_direction": None,
            "view_index": None,
            "quality_flag": None,
        }
    value = canonicalize_label(text) or ""
    value = re.sub(r"[^A-Z0-9/ -]+", " ", value.upper())
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"\s*-\s*", "-", value)
    value = re.sub(r"\s*/\s*", "/", value)
    tokens = set(re.findall(r"[A-Z]+(?:-[A-Z]+)?|\d+", value))
    fields: dict[str, Any] = {
        "side": "right" if {"RT", "RIGHT"} & tokens else None,
        "plane": (
            "transverse"
            if "TRANS" in tokens
            else "longitudinal"
            if "LONG" in tokens
            else None
        ),
        "organ": "thyroid" if {"THYROID", "ISTHMUS", "ISTH"} & tokens else None,
        "region": None,
        "sweep_direction": None,
        "view_index": None,
        "quality_flag": "limited_view" if "LIMITED" in tokens else None,
    }
    if {"LT", "LEFT"} & tokens:
        fields["side"] = "left"
    if "ISTHMUS" in tokens or "ISTH" in tokens:
        fields["region"] = "isthmus"
    elif "MID-INF" in value or "MID/INF" in value:
        fields["region"] = "mid_inferior"
    elif "SUP" in tokens:
        fields["region"] = "superior"
    elif "MID" in tokens:
        fields["region"] = "middle"
    elif "INF" in tokens:
        fields["region"] = "inferior"
    if "SUP-INF" in value or "S-I" in value:
        fields["sweep_direction"] = "superior_to_inferior"
    elif "MED-LAT" in value or "MED/LAT" in value or "MED-L" in value or "M-L" in value:
        fields["sweep_direction"] = "medial_to_lateral"
    elif "LAT-MED" in value or "L-M" in value:
        fields["sweep_direction"] = "lateral_to_medial"
    for match in re.finditer(r"\b(?:INF|MID|SUP)\s*[/ -]?\s*(\d+)\b", value):
        fields["view_index"] = int(match.group(1))
        break
    return fields


def detect_text_bbox(path: Path) -> tuple[int, int, int, int] | None:
    """Detect the bottom-center white label, excluding edge scale markers."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"Could not read image: {path}")
    height, width = image.shape
    y0, y1 = int(height * 0.70), int(height * 0.98)
    x0, x1 = int(width * 0.10), int(width * 0.90)
    crop = image[y0:y1, x0:x1]
    bright = (crop >= 180).astype(np.uint8)
    row_score = bright.sum(axis=1)
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for row, score in enumerate(row_score):
        if score >= max(20, int(width * 0.015)) and start is None:
            start = row
        if (score < max(20, int(width * 0.015)) or row == len(row_score) - 1) and start is not None:
            end = row - 1 if score < max(20, int(width * 0.015)) else row
            if end - start + 1 <= 45:
                runs.append((start, end))
            start = None
    if not runs:
        return None
    # The actual label is the strongest horizontal bright run in the lower band.
    start, end = max(runs, key=lambda pair: int(row_score[pair[0] : pair[1] + 1].sum()))
    region = bright[start : end + 1]
    ys, xs = np.where(region > 0)
    if len(xs) < 20:
        return None
    left, right = int(xs.min() + x0), int(xs.max() + x0)
    top, bottom = int(start + y0), int(end + y0)
    margin_x, margin_y = 8, 6
    return (
        max(0, left - margin_x),
        max(0, top - margin_y),
        min(width, right + margin_x + 1),
        min(height, bottom + margin_y + 1),
    )


def expand_bbox_for_multiline_label(
    bbox: tuple[int, int, int, int] | None,
    label: str | None,
    image_size: tuple[int, int] = (1054, 802),
) -> tuple[int, int, int, int] | None:
    """Include short auxiliary lines that OCR sees but row scoring may miss."""
    if bbox is None:
        return None
    width, height = image_size
    left, top, right, bottom = bbox
    canonical = canonicalize_label(label) or ""
    if "PRE BX" in canonical:
        top = max(0, top - 40)
    if re.search(r"\bR\d+\b", canonical):
        bottom = min(height, bottom + 55)
    return left, top, min(width, right), bottom


def clean_image(source: Path, destination: Path, bbox: tuple[int, int, int, int] | None) -> None:
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not read image: {source}")
    if bbox is not None:
        left, top, right, bottom = bbox
        image[top:bottom, left:right] = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), image):
        raise OSError(f"Could not write image: {destination}")


def _ocr_text(path: Path) -> tuple[str | None, str]:
    try:
        import pytesseract  # type: ignore
    except ImportError:
        pytesseract = None
    try:
        if pytesseract is not None and shutil.which("tesseract") is not None:
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                return None, "image_read_error"
            height, width = image.shape
            crop = image[int(height * 0.68) : int(height * 0.98), int(width * 0.08) : int(width * 0.92)]
            crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            crop = cv2.threshold(crop, 150, 255, cv2.THRESH_BINARY)[1]
            text = pytesseract.image_to_string(
                crop, config="--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/-"
            )
            return canonicalize_label(text), "ok:tesseract"

        global _RAPID_OCR
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        if _RAPID_OCR is None:
            _RAPID_OCR = RapidOCR()
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return None, "image_read_error"
        height, width = image.shape
        crop = image[int(height * 0.68) : int(height * 0.98), int(width * 0.08) : int(width * 0.92)]
        result, _elapsed = _RAPID_OCR(crop)
        if not result:
            return None, "rapidocr_no_text"
        text = " ".join(str(item[1]) for item in result if len(item) >= 3 and float(item[2]) >= 0.5)
        return canonicalize_label(text), "ok:rapidocr"
    except ImportError:
        return None, "ocr_engine_unavailable"
    except Exception as exc:  # OCR is an optional enrichment, never a hard failure.
        return None, f"ocr_error:{type(exc).__name__}"


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def _write_excel(path: Path, sequences: list[dict[str, Any]], frames: list[dict[str, Any]]) -> None:
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame(sequences).to_excel(writer, index=False, sheet_name="sequences")
        pd.DataFrame(frames).to_excel(writer, index=False, sheet_name="frames")


def build(args: argparse.Namespace) -> dict[str, int]:
    root = args.dataset_root.resolve()
    images_dir = root / "exported" / "images"
    masks_dir = root / "exported" / "masks"
    output = args.output_root.resolve()
    clean_dir = output / "images_clean"
    existing_sequences: dict[str, dict[str, Any]] = {}
    existing_frames: dict[str, dict[str, Any]] = {}
    if args.reuse_existing:
        sequence_path = output / "sequences.jsonl"
        frame_path = output / "frames.jsonl"
        if sequence_path.is_file():
            existing_sequences = {
                str(row["annot_id"]): row
                for row in (json.loads(line) for line in sequence_path.read_text(encoding="utf-8").splitlines())
            }
        if frame_path.is_file():
            existing_frames = {
                str(row["image_path"]): row
                for row in (json.loads(line) for line in frame_path.read_text(encoding="utf-8").splitlines())
            }
    overrides: dict[str, str] = {}
    if args.label_overrides and args.label_overrides.is_file():
        overrides = {
            str(key): str(value)
            for key, value in json.loads(args.label_overrides.read_text(encoding="utf-8")).items()
        }
    grouped: dict[str, list[tuple[dict[str, Any], Path, Path]]] = defaultdict(list)
    image_paths = sorted(images_dir.glob("*.png"))
    if args.limit is not None:
        image_paths = image_paths[: args.limit]
    for image_path in image_paths:
        info = parse_name(image_path.name)
        mask_path = masks_dir / f"{image_path.stem}_mask.png"
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing mask for {image_path.name}")
        grouped[info["annot_id"]].append((info, image_path, mask_path))

    sequence_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    for annot_id in sorted(grouped, key=str.casefold):
        items = sorted(grouped[annot_id], key=lambda item: (item[0]["source_frame_index"], item[0]["export_index"]))
        representative = [items[0], items[len(items) // 2], items[-1]]
        existing = existing_sequences.get(annot_id)
        if existing and existing.get("raw_label_text"):
            raw_label = str(existing["raw_label_text"])
            ocr_status = str(existing.get("ocr_status") or "ok:reused")
        else:
            ocr_results: list[tuple[str | None, str]] = []
            # Labels are stable within a cine-clip. Try the middle frame first and
            # use the endpoints only as fallbacks when OCR finds no text.
            for item in (representative[1], representative[0], representative[2]):
                result = _ocr_text(item[1])
                ocr_results.append(result)
                if result[0]:
                    break
            usable = [text for text, status in ocr_results if text]
            raw_label = usable[0] if usable else None
            successful_statuses = [status for text, status in ocr_results if text]
            ocr_status = Counter(successful_statuses).most_common(1)[0][0] if raw_label else ocr_results[0][1]
        if annot_id in overrides:
            raw_label = overrides[annot_id]
            ocr_status = "ok:manual_review"
        normalized = normalize_label(raw_label)
        video_id = f"thyroid_cine_clip__annot_{re.sub(r'[^a-z0-9]+', '_', annot_id.casefold()).strip('_')}"
        for frame_index, (info, image_path, mask_path) in enumerate(items):
            image_key = image_path.relative_to(root).as_posix()
            existing_frame = existing_frames.get(image_key)
            existing_bbox = existing_frame.get("text_bbox_xyxy") if existing_frame else None
            bbox = tuple(existing_bbox) if existing_bbox else detect_text_bbox(image_path)
            bbox = expand_bbox_for_multiline_label(bbox, raw_label)
            clean_path = clean_dir / image_path.name
            if not args.dry_run:
                unchanged = existing_bbox is not None and list(bbox or []) == list(existing_bbox)
                if not (args.reuse_existing and unchanged and clean_path.is_file()):
                    clean_image(image_path, clean_path, bbox)
            frame_rows.append(
                {
                    "video_id": video_id,
                    "annot_id": annot_id,
                    "frame_index": frame_index,
                    "source_frame_index": info["source_frame_index"],
                    "source_export_index": info["export_index"],
                    "image_path": image_path.relative_to(root).as_posix(),
                    "mask_path": mask_path.relative_to(root).as_posix(),
                    "clean_image_path": clean_path.relative_to(output).as_posix(),
                    "text_bbox_xyxy": list(bbox) if bbox else None,
                    "raw_label_text": raw_label,
                    **normalized,
                    "ocr_status": ocr_status,
                    "needs_review": raw_label is None or bbox is None,
                }
            )
        sequence_rows.append(
            {
                "video_id": video_id,
                "dataset": "thyroid_cine_clip",
                "annot_id": annot_id,
                "num_frames": len(items),
                "source_frame_min": items[0][0]["source_frame_index"],
                "source_frame_max": items[-1][0]["source_frame_index"],
                "source_frames_contiguous": all(
                    cur[0]["source_frame_index"] == prev[0]["source_frame_index"] + 1
                    for prev, cur in zip(items, items[1:])
                ),
                "raw_label_text": raw_label,
                **normalized,
                "ocr_status": ocr_status,
                "representative_frames": [item[1].name for item in representative],
            }
        )
    _write_jsonl(output / "sequences.jsonl", sequence_rows)
    _write_jsonl(output / "frames.jsonl", frame_rows)
    _write_excel(output / "thyroid_cine_clip_manifest.xlsx", sequence_rows, frame_rows)
    return {"sequences": len(sequence_rows), "frames": len(frame_rows), "needs_review": sum(row["needs_review"] for row in frame_rows)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Build manifests without writing cleaned PNGs.")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N images (smoke tests).")
    parser.add_argument("--reuse-existing", action="store_true", help="Reuse OCR text and text boxes from existing output manifests.")
    parser.add_argument("--label-overrides", type=Path, default=DEFAULT_LABEL_OVERRIDES, help="JSON mapping of manually reviewed annot_id labels.")
    args = parser.parse_args()
    summary = build(args)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
