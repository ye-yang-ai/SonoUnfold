from __future__ import annotations

import copy
import importlib.util
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/eval/prepare_p12_public_reuse.py"
SPEC = importlib.util.spec_from_file_location("prepare_p12_public_reuse", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _item(qa_id: str, chain_id: str, context: object = None) -> dict:
    return {
        "schema_version": "1.1",
        "item_id": f"{qa_id}::causal_video::model_conditioned",
        "qa_id": qa_id,
        "routing": {"chain_id": chain_id},
        "model_input": {"conditioned_context": context, "question": "q"},
        "audit": {
            "input_digest": f"digest-{qa_id}",
            "conditioned_context_digest": None if context is None else "context",
            "source_record_digest": f"source-{qa_id}",
        },
    }


def test_base_item_digest_ignores_materialized_context() -> None:
    base = _item("qa_1", "chain_1")
    base["model_input"]["media"] = [
        {"role": "current", "sequence_index": 0, "content_digest": "current"}
    ]
    materialized = copy.deepcopy(base)
    materialized["model_input"]["conditioned_context"] = {"answer": "A"}
    materialized["model_input"]["media"].append(
        {
            "role": "prior_stage_evidence",
            "sequence_index": 1,
            "content_digest": "prior",
        }
    )
    materialized["audit"]["input_digest"] = "materialized"
    materialized["audit"]["conditioned_context_digest"] = "context"
    assert MODULE._base_item_digest(base) == MODULE._base_item_digest(materialized)


def test_chain_groups_preserve_first_seen_order() -> None:
    items = [
        _item("qa_1", "chain_b"),
        _item("qa_2", "chain_a"),
        _item("qa_3", "chain_b"),
    ]
    groups = MODULE._chain_groups(items)
    assert [chain_id for chain_id, _ in groups] == ["chain_b", "chain_a"]
    assert [[row["qa_id"] for row in rows] for _, rows in groups] == [
        ["qa_1", "qa_3"],
        ["qa_2"],
    ]


def test_rewrite_prediction_does_not_mutate_source() -> None:
    source = {"run_id": "old", "qa_id": "qa_1"}
    rewritten = MODULE._rewrite_prediction(source, "new")
    assert source["run_id"] == "old"
    assert rewritten["run_id"] == "new"
