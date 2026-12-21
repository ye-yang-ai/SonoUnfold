"""Update docs/Dataset_selection/final_decision.md with video metadata stats."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


VIDEO_EXTENSIONS = {
    ".avi",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".webm",
    ".wmv",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


DEFAULT_DATASETS = [
    {
        "path": "Ultrasound video dataset/Maternal-Fetal Ultrasound Video Dataset",
        "organ": "产科 / 胎儿",
        "source": "公开数据集",
        "dataset_channel": "Maternal-Fetal Ultrasound Video Dataset / IUGC2024",
        "modality": "B-mode 超声视频",
        "label_type": "标准切面；分割；测量",
        "license": "待核验",
        "status": "已选择",
        "notes": "v0.1 最终公开数据集",
    },
    {
        "path": "Ultrasound video dataset/Thyroid Ultrasound Cine-clip",
        "frame_mode": "thyroid_annot_id",
        "organ": "甲状腺",
        "source": "公开数据集",
        "dataset_channel": "Thyroid Ultrasound Cine-clip",
        "modality": "B-mode 超声 cine-clip",
        "label_type": "病灶 ROI；分割；报告/标签",
        "license": "待核验",
        "status": "已选择",
        "notes": "v0.1 最终公开数据集；导出帧按 annot_id 分组为视频序列",
    },
    {
        "path": "Ultrasound video dataset/BUSV",
        "frame_mode": "busv_rawframes",
        "organ": "乳腺",
        "source": "公开数据集",
        "dataset_channel": "BUSV / BUV / BreastVid",
        "modality": "超声视频 / 导出帧",
        "label_type": "良恶性；bbox",
        "license": "非商业科研/教学用途；需核验",
        "status": "已选择",
        "notes": "v0.1 最终公开数据集；rawframes 按类别/视频目录分组",
    },
    {
        "path": "Ultrasound video dataset/Brachial Plexus US",
        "organ": "臂丛神经",
        "source": "公开数据集",
        "dataset_channel": "Brachial Plexus US",
        "modality": "B-mode 超声视频",
        "label_type": "bbox；active contour mask；针道标注",
        "license": "非商业 DUA；需核验",
        "status": "已选择",
        "notes": "v0.1 最终公开数据集",
    },
    {
        "path": "Ultrasound video dataset/COVID-BLUES",
        "organ": "肺",
        "source": "公开数据集",
        "dataset_channel": "COVID-BLUeS",
        "modality": "肺部超声视频",
        "label_type": "严重程度；A-lines/B-lines；comments",
        "license": "CC BY-NC-ND 4.0；需核验",
        "status": "已选择",
        "notes": "v0.1 最终肺超组合",
    },
    {
        "path": "Ultrasound video dataset/COVIDx-US",
        "organ": "肺",
        "source": "公开数据集",
        "dataset_channel": "COVIDx-US",
        "modality": "POCUS 肺部超声视频",
        "label_type": "分类标签；LUSS；probe；metadata",
        "license": "来源 license 混合；需核验",
        "status": "已选择",
        "notes": "v0.1 最终肺超组合",
    },
    {
        "path": "Ultrasound video dataset/POCOVID POCUS",
        "organ": "肺",
        "source": "公开数据集",
        "dataset_channel": "POCOVID / POCUS",
        "modality": "POCUS 肺部超声视频",
        "label_type": "label；LUSS；征象；comments；metadata",
        "license": "metadata 中逐条记录 license；需核验",
        "status": "已选择",
        "notes": "v0.1 最终肺超组合",
    },
    {
        "path": "Ultrasound video dataset/Youtube/crop/videos",
        "organ": "多器官",
        "source": "YouTube 裁剪片段",
        "dataset_channel": "清洗后的 YouTube clips",
        "modality": "超声视频片段",
        "label_type": "人工审核 / 后续 VQA 标注",
        "license": "YouTube 来源条款；需逐视频核验",
        "status": "裁剪后选择",
        "notes": "后续最终清洗和裁剪后的 YouTube 视频片段",
    },
]


@dataclass
class VideoMeta:
    duration: float | None
    fps: float | None
    width: int | None
    height: int | None


@dataclass
class FrameSequenceMeta:
    sequence_count: int
    total_frames: int
    min_frames: int | None
    max_frames: int | None
    resolutions: list[str]


def parse_rate(value: str | None) -> float | None:
    if not value or value == "0/0":
        return None
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return None


def probe_video(path: Path, ffprobe_bin: str) -> VideoMeta:
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "format=duration:stream=width,height,avg_frame_rate,r_frame_rate,duration",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return VideoMeta(duration=None, fps=None, width=None, height=None)

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return VideoMeta(duration=None, fps=None, width=None, height=None)

    streams = payload.get("streams") or []
    stream = streams[0] if streams else {}
    fmt = payload.get("format") or {}

    duration = stream.get("duration") or fmt.get("duration")
    try:
        duration_value = float(duration) if duration is not None else None
    except ValueError:
        duration_value = None

    fps = parse_rate(stream.get("avg_frame_rate")) or parse_rate(stream.get("r_frame_rate"))
    return VideoMeta(
        duration=duration_value,
        fps=fps,
        width=stream.get("width"),
        height=stream.get("height"),
    )


def iter_videos(path: Path) -> list[Path]:
    if not path.exists():
        return []
    if path.is_file():
        return [path] if path.suffix.lower() in VIDEO_EXTENSIONS else []
    return sorted(
        child for child in path.rglob("*") if child.is_file() and child.suffix.lower() in VIDEO_EXTENSIONS
    )


def read_image_size(path: Path) -> tuple[int, int] | None:
    try:
        with path.open("rb") as file:
            header = file.read(32)
            if header.startswith(b"\x89PNG\r\n\x1a\n") and len(header) >= 24:
                width, height = struct.unpack(">II", header[16:24])
                return width, height
            if header.startswith(b"\xff\xd8"):
                file.seek(2)
                while True:
                    marker_start = file.read(1)
                    if not marker_start:
                        return None
                    if marker_start != b"\xff":
                        continue
                    marker = file.read(1)
                    while marker == b"\xff":
                        marker = file.read(1)
                    if marker in {b"\xc0", b"\xc1", b"\xc2", b"\xc3"}:
                        file.read(3)
                        height, width = struct.unpack(">HH", file.read(4))
                        return width, height
                    length_bytes = file.read(2)
                    if len(length_bytes) != 2:
                        return None
                    segment_length = struct.unpack(">H", length_bytes)[0]
                    file.seek(segment_length - 2, 1)
    except OSError:
        return None
    return None


def summarize_frame_sequences(path: Path, mode: str | None) -> FrameSequenceMeta | None:
    if not path.exists() or not mode:
        return None

    sequence_counts: list[int] = []
    sample_images: list[Path] = []

    if mode == "thyroid_annot_id":
        image_dir = path / "exported" / "images"
        groups: dict[str, int] = {}
        for image_path in image_dir.glob("*"):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            parts = image_path.stem.split("_")
            annot_parts = [part for part in parts if part.startswith("annot-")]
            if not annot_parts:
                continue
            annot_id = annot_parts[0].removeprefix("annot-")
            groups[annot_id] = groups.get(annot_id, 0) + 1
            if len(sample_images) < 50:
                sample_images.append(image_path)
        sequence_counts = list(groups.values())

    elif mode == "busv_rawframes":
        rawframes_dir = path / "rawframes"
        for label_dir in rawframes_dir.iterdir() if rawframes_dir.exists() else []:
            if not label_dir.is_dir():
                continue
            for video_dir in label_dir.iterdir():
                if not video_dir.is_dir():
                    continue
                images = [
                    image_path
                    for image_path in video_dir.iterdir()
                    if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS
                ]
                if images:
                    sequence_counts.append(len(images))
                    if len(sample_images) < 50:
                        sample_images.append(images[0])

    resolutions = []
    for image_path in sample_images:
        size = read_image_size(image_path)
        if size:
            resolutions.append(f"{size[0]}x{size[1]}")

    if not sequence_counts:
        return FrameSequenceMeta(0, 0, None, None, resolutions)

    return FrameSequenceMeta(
        sequence_count=len(sequence_counts),
        total_frames=sum(sequence_counts),
        min_frames=min(sequence_counts),
        max_frames=max(sequence_counts),
        resolutions=resolutions,
    )


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "待补充"
    rounded = int(round(seconds))
    hours, remainder = divmod(rounded, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_mixed(values: list[str]) -> str:
    unique = sorted(set(values))
    if not unique:
        return "待补充"
    if len(unique) == 1:
        return unique[0]
    if len(unique) <= 3:
        return "; ".join(unique)
    return "Mixed"


def format_fps(values: list[float]) -> str:
    rounded = [round(value, 3) for value in values if value and value > 0]
    unique = sorted(set(rounded))
    if not unique:
        return "待补充"
    if len(unique) == 1:
        value = unique[0]
        return f"{value:g}"
    if len(unique) <= 3:
        return "; ".join(f"{value:g}" for value in unique)
    return "Mixed"


def escape_md(value: object) -> str:
    text = str(value) if value is not None else ""
    return text.replace("|", "\\|").replace("\n", " ").strip() or "待补充"


def summarize_entry(entry: dict[str, str], repo_root: Path, ffprobe_bin: str) -> list[str]:
    target = repo_root / entry["path"]
    videos = iter_videos(target)
    frame_summary = summarize_frame_sequences(target, entry.get("frame_mode"))

    if not videos and frame_summary and frame_summary.sequence_count:
        notes = (
            f"{entry['notes']}；共 {frame_summary.total_frames} 帧；"
            f"每个序列 {frame_summary.min_frames}-{frame_summary.max_frames} 帧；"
            "导出帧中无法直接获得时长/FPS"
        )
        return [
            entry["organ"],
            entry["source"],
            entry["dataset_channel"],
            str(frame_summary.sequence_count),
            "待补充",
            "待补充",
            "待补充",
            format_mixed(frame_summary.resolutions),
            entry["modality"],
            entry["label_type"],
            entry["license"],
            entry["status"],
            notes,
        ]

    metas = [probe_video(path, ffprobe_bin) for path in videos]

    durations = [meta.duration for meta in metas if meta.duration is not None]
    total_duration = sum(durations) if durations else None
    avg_duration = total_duration / len(durations) if durations else None
    fps_values = [meta.fps for meta in metas if meta.fps is not None]
    resolutions = [
        f"{meta.width}x{meta.height}"
        for meta in metas
        if meta.width is not None and meta.height is not None
    ]

    notes = entry["notes"]
    if not target.exists():
        notes = f"{notes}；本地路径不存在"
    elif not videos:
        notes = f"{notes}；未发现本地视频文件"
    elif len(durations) != len(videos):
        missing = len(videos) - len(durations)
        notes = f"{notes}；{missing} 个视频缺少时长 metadata"

    return [
        entry["organ"],
        entry["source"],
        entry["dataset_channel"],
        str(len(videos)),
        format_duration(total_duration),
        format_duration(avg_duration),
        format_fps(fps_values),
        format_mixed(resolutions),
        entry["modality"],
        entry["label_type"],
        entry["license"],
        entry["status"],
        notes,
    ]


def build_markdown(rows: list[list[str]]) -> str:
    public_total = sum(int(row[3]) for row in rows if row[1] == "公开数据集")
    youtube_total = sum(int(row[3]) for row in rows if row[1] == "YouTube 裁剪片段")
    lines = [
        "# 最终数据集选择",
        "",
        "本表记录最终选择的公开数据集，以及后续裁剪清洗后的 YouTube 超声视频片段。表格设计尽量保持脚本友好，便于后续自动更新视频统计信息。",
        "",
        "对于以导出帧形式存储的数据集，`视频数量` 表示按帧序列重组得到的视频序列数量。",
        "",
        "| 器官 | 来源 | 数据集 / 频道 | 视频数量 | 总时长 | 平均时长 | FPS | 分辨率 | 模态 | 标签类型 | License | 状态 | 备注 |",
        "|---|---|---|---:|---:|---:|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(escape_md(value) for value in row) + " |")

    lines.extend(
        [
            "",
            "## 总体概况",
            "",
            f"- 已选择公开数据集：7 个，共 {public_total} 个视频或由帧重组得到的视频序列。",
            f"- 已选择 YouTube 裁剪片段：当前 crop metadata 中记录为 {youtube_total} 个。",
            "- YouTube 原始候选视频池：当前已有 41 个下载/来源视频，后续需要完成最终片段裁剪和筛选。",
            "- `TBD` 表示当前本地文件或 metadata 中还没有可靠数值，后续需要补充。",
            "",
            "## 能力维度说明",
            "",
            "| 阶段 | 能力维度 | 主要考察内容 |",
            "|---|---|---|",
            "| T1 | 扫查过程理解 | 识别检查语境、目标器官、切面、扫查协议和探头操作流程。 |",
            "| T2 | 时序定位能力 | 判断关键切面、病灶、测量、伪影或动态事件在视频中何时出现。 |",
            "| T3 | 空间定位能力 | 在关键帧中定位器官、解剖结构、病灶、测量对象或 ROI。 |",
            "| T4 | 临床相关问答与报告整理 | 基于可追溯证据回答临床问题，并整理 finding 或报告式输出。 |",
            "",
            "## 公开数据集概括",
            "",
            "| 数据集 | 器官 / 场景 | 数量 | 关键统计 | 最重要的可用证据 | 适合考察的能力维度 |",
            "|---|---|---:|---|---|---|",
            "| Maternal-Fetal Ultrasound Video Dataset / IUGC2024 | 产科 / 胎儿；经会阴产时超声 | 774 个视频 | 总时长 00:45:30；24 FPS；512x512 | 标准切面、胎头/耻骨联合分割、landmark、AoP/HSD 测量 | T1, T2, T3, T4 |",
            "| Thyroid Ultrasound Cine-clip | 甲状腺结节 | 192 个重组帧序列 | 17,412 帧；每个序列 11-442 帧；1054x802；时长/FPS 待补充 | 病灶 ROI、分割/mask、报告或诊断标签 | T2, T3, T4 |",
            "| BUSV / BUV / BreastVid | 乳腺病灶 | 186 个重组帧序列 | 1,760 帧；每个序列 9-10 帧；分辨率 mixed；时长/FPS 待补充 | 良恶性标签、病灶 bbox、帧级病灶可见性 | T2, T3, T4 |",
            "| Brachial Plexus US | 臂丛神经 / 区域麻醉 | 227 个视频 | 总时长 00:36:19；平均 00:00:10；FPS mixed；观察到 3 种分辨率 | 解剖 bbox、active contour mask、针道标注、轨迹/探头运动证据 | T1, T2, T3 |",
            "| COVID-BLUeS | 肺超；BLUE-point LUS；COVID 疑似患者 | 362 个视频 | 总时长 00:21:10；25 FPS；350x350 | 严重程度评分、A-lines、B-lines、comments | T2, T4 |",
            "| COVIDx-US | 肺部 POCUS；COVID / 肺炎 / 正常 / 其他 | 204 个视频 | 总时长 00:19:48；FPS mixed；分辨率 mixed | 分类标签、LUSS、探头类型、metadata、mask/处理帧 | T1, T2, T4 |",
            "| POCOVID / POCUS | 肺部 POCUS；急诊/床旁超声 | 120 个视频 | 总时长 00:11:46；FPS mixed；分辨率 mixed | label、Lung Severity Score、probe、framerate、resolution、length、MD comments、超声征象 | T1, T2, T4 |",
            "",
            "## YouTube 原始视频池器官统计",
            "",
            "下表统计的是当前 YouTube 原始候选视频池，不是最终裁剪清洗后的片段集合。最终 clip 级统计应在 crop videos 导出后更新。",
            "",
            "| 器官 / 解剖类型 | 原始 YouTube 视频数 | 主要用途 | 适合考察的能力维度 |",
            "|---|---:|---|---|",
            "| 泌尿系统 / 肾脏 / 膀胱 / 前列腺 | 8 | 肾脏、膀胱、泌尿系统和前列腺扫查流程视频 | T1, T2, T3 |",
            "| 肝胆 / 肝脏 / 胆囊 / CBD | 7 | 肝脏和胆囊扫查协议、POCUS 教学视频 | T1, T2, T3 |",
            "| 肌骨 | 6 | 跟腱、膝关节、髋部和肌腱评估视频 | T1, T2, T3 |",
            "| 产科 / 胎儿 | 4 | 早孕和孕晚期扫查流程视频 | T1, T2 |",
            "| 血管 | 4 | 颈动脉/椎动脉、DVT、腹主动脉、颈静脉 POCUS 视频 | T1, T2, T3 |",
            "| 胃肠道 / 阑尾 / 肠管 | 3 | 胃肠道和阑尾扫查技术视频 | T1, T2, T3 |",
            "| 胰腺 | 3 | 胰腺扫查流程视频 | T1, T2, T3 |",
            "| 腹部多器官 | 2 | 常规腹部和上腹部扫查流程视频 | T1, T2 |",
            "| 肺 | 1 | 肺部 POCUS 教学视频 | T1, T2, T4 |",
            "| 甲状腺 / 颈部 | 1 | 甲状腺超声扫查协议视频 | T1, T2, T3 |",
            "| 心脏 | 1 | 胸骨旁心脏切面教学视频；保留为来源 metadata，但不属于当前非心超核心范围 | T1, T2 |",
            "| 主动脉 / 脾脏 | 1 | 腹主动脉和脾脏超声教程 | T1, T2, T3 |",
            "",
            "## 数据集与能力维度匹配",
            "",
            "| 数据集 / 来源类型 | T1 | T2 | T3 | T4 | 说明 |",
            "|---|---|---|---|---|---|",
            "| Maternal-Fetal / IUGC2024 | 强 | 强 | 强 | 中 | 适合标准切面、测量、分割和关键帧类任务。 |",
            "| Thyroid Cine-clip | 中 | 强 | 强 | 强 | 适合病灶 ROI、报告/标签一致性和甲状腺结节相关 QA。 |",
            "| BUSV / BreastVid | 中 | 强 | 强 | 强 | 适合病灶可见性、bbox grounding 和良恶性标签相关 QA。 |",
            "| Brachial Plexus US | 强 | 强 | 强 | 中 | 适合解剖结构、针道/轨迹和动态扫查相关任务。 |",
            "| COVID-BLUeS | 中 | 强 | 弱 | 强 | 适合肺超征象、严重程度、A-line/B-line 证据和 metadata/comment 相关 QA。 |",
            "| COVIDx-US | 强 | 强 | 中 | 强 | 适合肺部 POCUS 分类识别、来源 metadata 和临床标签 QA。 |",
            "| POCOVID / POCUS | 强 | 强 | 中 | 强 | 适合肺超严重程度、probe/metadata、征象和医生评论相关 QA。 |",
            "| YouTube 原始视频池 / 未来裁剪片段 | 强 | 强 | 中 | 中 | 适合扫查流程、器官识别、切面转换和教学 transcript 辅助任务。 |",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scan selected ultrasound video datasets and update final_decision.md."
    )
    parser.add_argument("--root", default=".", help="Repository root.")
    parser.add_argument(
        "--out-md",
        default="docs/Dataset_selection/final_decision.md",
        help="Markdown table output path.",
    )
    parser.add_argument("--ffprobe-bin", default="ffprobe", help="ffprobe executable.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.root).resolve()
    output_path = (repo_root / args.out_md).resolve()

    rows = [
        summarize_entry(entry, repo_root=repo_root, ffprobe_bin=args.ffprobe_bin)
        for entry in DEFAULT_DATASETS
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(build_markdown(rows), encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
