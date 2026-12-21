"""Refresh a P4 model run's Direct anchor after downstream-only retries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from usvqa.eval.anchors import load_direct_anchor  # noqa: E402
from usvqa.eval.config import load_jsonl, load_run_config, write_run_config  # noqa: E402
from usvqa.release.runtime import ReleaseLoader  # noqa: E402
from usvqa.runtime.hashing import canonical_digest  # noqa: E402
from usvqa.runtime.schemas import validate_contract  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--expected-w1-digest")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    config = load_run_config(ROOT, run_dir)
    if config["prompt"]["reasoning_mode"] != "model_conditioned" or config["selection"]["protocols"] != ["P4"]:
        raise ValueError("Expected a P4 model-conditioned run")
    old_metadata = config["direct_anchor"]
    direct_dir = ROOT / str(old_metadata["run_dir"])
    items = load_jsonl(direct_dir / "compiled_inputs.jsonl")
    predictions = load_jsonl(direct_dir / "predictions.jsonl")
    by_item = {str(row["item_id"]): row for row in predictions}
    if len(by_item) != len(predictions):
        raise ValueError("Direct predictions contain duplicate item IDs")
    w1_rows = [by_item[str(item["item_id"])] for item in items if item["routing"]["stage"] == "W1"]
    digest = canonical_digest(w1_rows)
    if args.expected_w1_digest is None:
        print(f"w1_digest={digest}")
        return 0
    if digest != args.expected_w1_digest:
        raise ValueError("W1 anchor predictions changed during downstream retries")

    release = ReleaseLoader(
        ROOT,
        ROOT / str(config["benchmark"]["release_root"]),
        language=str(config["prompt"]["language"]),
        allowed_statuses=(str(config["benchmark"]["release_status"]),),
    )
    anchor = load_direct_anchor(
        repo_root=ROOT,
        run_dir=direct_dir,
        protocol="P4",
        model_profile_digest=str(config["model"]["profile_digest"]),
        selection_digest=str(config["selection"]["selection_digest"]),
        source_by_qa=release.records_by_qa_id(config["selection"]["datasets"]),
        expected_identity=dict(config["benchmark"]["identity"]),
        expected_input_policy=dict(config["input_policy"]),
        expected_language=str(config["prompt"]["language"]),
    )
    new_metadata = anchor.metadata
    stable_keys = set(old_metadata) - {"predictions_digest", "audit_report_digest"}
    if any(old_metadata[key] != new_metadata[key] for key in stable_keys):
        raise ValueError("Direct anchor changed beyond prediction and audit digests")
    manifest_path = run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("direct_anchor") != old_metadata:
        raise ValueError("Run manifest and config disagree on Direct anchor")
    if args.check:
        if old_metadata != new_metadata:
            raise ValueError("Model run does not reference the current Direct anchor")
        print(f"w1_digest={digest} anchor_current=1")
        return 0
    config["direct_anchor"] = new_metadata
    manifest["direct_anchor"] = new_metadata
    validate_contract(ROOT, "run_config", config)
    config_tmp = run_dir / "run_config.anchor-refresh.tmp.yaml"
    manifest_tmp = run_dir / "run_manifest.anchor-refresh.tmp.json"
    write_run_config(config_tmp, config)
    manifest_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    config_tmp.replace(run_dir / "run_config.yaml")
    manifest_tmp.replace(manifest_path)
    print(f"w1_digest={digest} anchor_refreshed=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
