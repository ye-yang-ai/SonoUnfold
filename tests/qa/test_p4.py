from __future__ import annotations

from pathlib import Path

from PIL import Image

from usvqa.qa.p4 import (
    P4TimingSpec,
    build_benchmark_timeline,
    build_timeline,
    complete_window,
    fixed_history_query,
    select_balanced_positive_cases,
    select_same_video_non_history_candidate,
    source_time_audit,
    time_to_bin,
)


def test_fixed_history_query_uses_consecutive_benchmark_frames() -> None:
    video = {"video_id": "v", "num_frames": 49, "fps": 8.0}
    frames = [
        {"frame_index": frame, "timestamp_sec": frame / 8.0}
        for frame in range(49)
    ]
    timeline = build_benchmark_timeline(video, frames, 4.0)
    assert timeline is not None
    indices, timestamps = timeline
    spec = P4TimingSpec(
        history_seconds=3.0,
        sampling_fps=4.0,
        horizon_seconds=3.0,
        bins_seconds=((0.0, 1.0), (1.0, 2.0), (2.0, 3.0)),
        track="P4-Core",
    )
    assert complete_window(timestamps, 24, spec)
    query = fixed_history_query(
        video_id="v",
        query_frame=24,
        indices=indices,
        timestamps=timestamps,
        spec=spec,
        seed=7,
    )
    assert query["sampled_frame_indices"] == list(range(12, 25))
    assert query["time_basis"] == "frame_index"
    assert query["history_frame_count"] == 13
    assert query["forecast_frame_count"] == 12
    assert query["time_metadata_visible_to_model"] is False
    assert "benchmark_fps" not in query
    assert "sampled_relative_timestamps_seconds" not in query


def test_timeline_without_timestamps_requires_registered_fps() -> None:
    frames = [{"frame_index": frame, "timestamp_sec": None} for frame in range(4)]
    assert build_timeline({"num_frames": 4, "fps": None}, frames) is None
    assert build_timeline({"num_frames": 4, "fps": 2.0}, frames) == (
        [0, 1, 2, 3],
        [0.0, 0.5, 1.0, 1.5],
    )


def test_source_time_audit_is_explicitly_audit_only() -> None:
    video = {"num_frames": 2, "fps": 20.0, "timestamp_source": "fps"}
    frames = [{"frame_index": 0}, {"frame_index": 1}]

    audit = source_time_audit(video, frames, query_frame=0, target_frame=1)

    assert audit["role"] == "audit_only"
    assert audit["time_to_target_seconds"] == 0.05


def test_time_bins_are_open_left_and_closed_right() -> None:
    bins = ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0))
    assert time_to_bin(0.001, bins) == 0
    assert time_to_bin(1.0, bins) == 0
    assert time_to_bin(1.001, bins) == 1
    assert time_to_bin(2.0, bins) == 1
    assert time_to_bin(3.0, bins) == 2


def test_balanced_selection_respects_video_support() -> None:
    candidates = {
        f"v{index}": {
            bin_index: [{"query": index * 10 + bin_index, "target": 99, "bin": bin_index}]
            for bin_index in supported
        }
        for index, supported in enumerate(
            ({0}, {0}, {1}, {1}, {2}, {2}, {0, 1, 2}, {0, 1, 2}, {0, 1, 2})
        )
    }
    selected = select_balanced_positive_cases(candidates, bin_count=3, seed=11)
    assert len(selected) == 9
    counts = [sum(row["bin"] == index for row in selected.values()) for index in range(3)]
    assert counts == [3, 3, 3]


def test_future_distractor_prefers_same_video_pre_query_non_history_frame(
    tmp_path: Path,
) -> None:
    paths: dict[str, Path] = {}
    for name, color in {
        "correct": (255, 0, 0),
        "same_as_correct": (255, 0, 0),
        "before": (0, 0, 255),
        "history": (0, 0, 200),
        "after": (0, 255, 0),
    }.items():
        path = tmp_path / f"{name}.png"
        Image.new("RGB", (20, 20), color).save(path)
        paths[name] = path

    selected = select_same_video_non_history_candidate(
        correct_frame_path=paths["correct"],
        candidates=[
            (1, paths["same_as_correct"]),
            (2, paths["before"]),
            (4, paths["history"]),
            (8, paths["after"]),
        ],
        history_frames={3, 4, 5},
        query_frame=5,
        seed_key="fixture",
    )

    assert selected is not None
    frame, path, policy = selected
    assert (frame, path) == (2, paths["before"])
    assert policy == "same_video_pre_query_non_history_non_target"


def test_p4_chain_audit_requires_positive_and_all_three_stages():
    from usvqa.qa.p4 import complete_positive_chain_audit

    def row(chain, stage, answer="A"):
        result = {"protocol": "P4", "chain_id": chain, "forecast_step": stage,
                  "video_id": chain, "dataset_id": "dataset", "split": "test",
                  "choices": {"A": "Yes", "B": "No"}, "answer": answer}
        if stage == "W3":
            result["choice_assets"] = {"A": "a.png", "B": "b.png"}
        return result

    rows = [row("complete", s) for s in ("W1", "W2", "W3")]
    rows += [row("incomplete", s) for s in ("W1", "W2")]
    rows += [row("negative", "W1", "B"), row("negative", "W2"), row("negative", "W3")]
    rows += [row("duplicate", s) for s in ("W1", "W2", "W2", "W3")]
    result = complete_positive_chain_audit(rows)
    assert result["generated_complete_chain_count"] == 1
    assert result["generated_w1_yes_count"] == 3
    assert {entry["chain_id"] for entry in result["invalid_chains"]} == {
        "incomplete", "negative", "duplicate"
    }
    assert "w1_gold_not_yes" in next(x["reasons"] for x in result["invalid_chains"]
                                      if x["chain_id"] == "negative")


def test_formal_p4_chain_filter_rejects_incomplete_negative_and_duplicate_assets(tmp_path):
    from usvqa.qa.p4 import select_formal_p4_chains
    (tmp_path / "a.png").write_bytes(b"image a")
    (tmp_path / "b.png").write_bytes(b"image b")
    (tmp_path / "same.png").write_bytes(b"image a")
    def chain(name, *, negative=False, missing=False, duplicate=False):
        rows = []
        for i, stage in enumerate(("W1", "W2", "W3")):
            if missing and stage == "W3": continue
            row = {"protocol": "P4", "chain_id": name, "forecast_step": stage, "qa_id": name + "_" + stage,
                   "dataset_id": "maternal_fetal_iugc2024", "video_id": name, "split": "test",
                   "choices": {"A": "Yes", "B": "No"}, "answer": "B" if negative and stage == "W1" else "A",
                   "forecast_target_evidence_ids": ["future-evidence"],
                   "query": {"frame": 2, "p4_track": "P4-short", "history_frame_count": 3,
                             "forecast_frame_count": 4, "sampled_frame_indices": [0, 1, 2]}}
            if stage == "W3": row["choice_assets"] = {"A": "a.png", "B": "same.png" if duplicate else "b.png"}
            rows.append(row)
        return rows
    rows = chain("ok") + chain("negative", negative=True) + chain("missing", missing=True) + chain("duplicate", duplicate=True)
    accepted, report = select_formal_p4_chains(rows, repo_root=tmp_path)
    assert [row["chain_id"] for row in accepted] == ["ok"] * 3
    assert report["candidate_chains"] == 4 and report["accepted_chains"] == 1
    reasons = {row["chain_id"]: row["reasons"] for row in report["excluded_chains"]}
    assert "w1_gold_not_yes" in reasons["negative"]
    assert "stages_not_exactly_w1_w2_w3" in reasons["missing"]
    assert "w3_candidate_duplicate_content" in reasons["duplicate"]
