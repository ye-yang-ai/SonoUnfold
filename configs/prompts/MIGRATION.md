# Prompt Migration Plan

The existing `configs/eval/legacy/prompts/` tree is immutable compatibility data.
Migration creates new protocol IDs and new run IDs; it does not move or rewrite
files referenced by completed experiments.

| Legacy family | Canonical destination | State | Notes |
| --- | --- | --- | --- |
| `direct_{en,zh}_v*` | `qa/direct/<language>/prompt.yaml` | drafted | Independent prompt with no prior-context placeholder. |
| `model_conditioned_{en,zh}_v*` | `qa/conditioned/<language>/model_conditioned.yaml` | drafted | Requires SemanticStageBundle and media propagation. |
| `gold_conditioned_{en,zh}_v*` | `qa/conditioned/<language>/gold_conditioned.yaml` | drafted | Requires SemanticStageBundle and media propagation. |
| latest root-level `p3_gate_*` | `p3_gate/<gate_type>/{en,zh}.{yaml,txt}` | migrated | Five semantic gate types, using the general JSON No/Yes output contract. |
| nested P3 output variants | not migrated | legacy only | Label, A/B, and X/Y variants remain only under the frozen legacy root. |

QA prompt directories are intentionally unversioned. The current protocol
revision is recorded in config fields and template IDs. Conditioned v2 uses
`semantic_stage_bundle.v1` and `previous_valid_stage_only`.

## Activation sequence

1. Validate the Direct and Conditioned prompt bodies and
   `semantic_stage_bundle.v1` against the benchmark specification.
2. Test question/choice preservation, answer sources, invalid responses,
   stage barriers, media transport, digest and resume.
3. Point new runs to canonical prompt paths and verify all actual requests.
4. Complete model-capability and small-scale smoke validation before activation.
5. Preserve legacy configurations and their original digests for old runs.

Draft status remains in force until all applicable checks pass. Prompt and
bundle changes require new digests and must not be used to resume older runs.
