# Gemma 4 V2 parser v2.3: target-native compatibility

Implementation: `gemma4-provenance-v2.3`. The authoritative input remains the
candidate dataset's `dataset_schema.md`. Original tools, snapshots, source rows,
and splits are never changed. This policy describes the **local DeepSpec target
inference path**, not a claim that every upstream provider's validation or
constrained-decoding behavior has been reproduced.

## Scope and data flow

JSONL → `ConversationCollator` → `preprocess_record` → shared
`gemma4_protocol.render_record` → IDs and ownership mask → future target cache →
`CacheCollator` → DFlash/DSpark or EAGLE-3 trainer. DFlash's configuration uses
`Gemma4DSparkTrainer` with auxiliary heads disabled. The tokenizer profiler also
imports this parser; it was not executed. Public benchmarks and the legacy V1
LiteLLM evaluator remain unchanged. Ordinary V1 training uses the shared renderer.

V2 evaluation uses the same adaptation and native rendering implementation.
`final_response_index` separates history from held-out generation. Source snapshots
are checked against documented CPU normalization, never appended to model input.
Unsupported schema versions fail explicitly. CPU quarantine rules remain intact.

## Native schema projection, not tool-payload rewriting

The exact original `tools` value is passed to the official native template. No key
is removed from the input dataset or the render input, no constraint is inserted
into descriptions/system text, and no referenced definition is invented. The new
checker distinguishes native visibility from upstream API semantics.

| Fields/context | Verified native behavior | v2.3 policy |
| --- | --- | --- |
| Function name/description; root parameter type/properties/required | Rendered | Validate types/names and retain |
| Property description/type/nullable; object properties/required | Rendered | Retain and recursively validate |
| String-property enum | Rendered through native argument formatter | Retain |
| Property default/title/example/examples | Omitted | Metadata omission flag; do not fill missing arguments |
| Root parameter description/title/default/$schema | Omitted | Metadata omission flag; source preserved |
| Tool/function strict | Omitted | Boolean only; runtime-contract omission flag |
| Property minimum/maximum/exclusive bounds; min/max length/items/properties; uniqueItems/pattern/format | Omitted | Finite correctly typed scalar constraints allowed under local unconstrained-native-sampling policy; explicit omission flag |
| Boolean additionalProperties | Usually omitted at root/property | Same local-policy flag; a schema-valued additionalProperties is rejected |
| Non-string property enum | Omitted | Constraint omission flag under the same local policy |
| Array items descriptor keys | Native iterates keys and serializes them; e.g. minimum remains visible | Context-sensitive handling, not a universal omission allowlist |
| Generic array without items, or with empty items | Native represents an unspecified item type | Supported without inventing a type |
| $ref/$dynamicRef, $defs/definitions/defs, anyOf/oneOf/allOf, conditional schemas, const, unknown type unions | Native cannot reliably resolve/preserve essential structure | Reject with a specific reference/composition/type reason |
| Unknown extensions, x-nullable/optional/any_of | Semantics not certified | Reject, not blindly allowed |
| Property-position object with no properties but extra keys | Native fallback may interpret extras as property declarations | Reject `native_object_fallback_ambiguous` |

Names must be nonempty native-safe word/dot/hyphen strings. Tool-definition names
are unique. Argument objects and nested keys are checked, JSON values must be
representable and numeric values finite. Malformed argument JSON and native null
arguments remain rejected. Result IDs and optional names must match pending calls;
history calls must be resolved, while final generated calls need no invented result.
These checks are **not** full JSON Schema validation of generated arguments: a
local unconstrained model can generate an argument violating an omitted constraint.
Such traces are not certified safe to execute.

The repository evaluator samples target logits without a tool-schema grammar or
runtime tool executor. This justifies matching native model-visible schema tokens,
not reconstructing an upstream strict-mode API contract. No Portal deployment
configuration establishing constrained decoding was available in the inspected
repository. If a future deployment enforces `strict`, grammar constraints, default
insertion, or post-generation schema validation, separately validate that pipeline;
do not assume this evaluation reproduces it.

Source `tool_choice`, `parallel_tool_calls`, `response_format`, and source sampling
settings remain provenance, not a promise that the local evaluator enforces the
same API contract. Evaluation uses the documented fixed local sampling settings;
omitted runtime controls are not injected into model-visible descriptions.

Adaptation codes are distinct from rejection codes: `native_omits_metadata:*`,
`native_omits_constraint:*`, and `target_policy:unconstrained_native_sampling`.
Successfully rendered rows list all applied adaptations. Rejected rows report the
first stopping reason; an empty invariants/flags object does not certify unchecked
stages. Full per-field unique-record cross-tabs live in `schema_field_diagnosis.json`.
Native real-data differential probes use diagnostic copies only and emit no values.

## Historical text, reasoning, and tool causality

The native template renders a tool-calling message as reasoning → calls → scanned
external results → accompanying text. Therefore nonempty text co-located with a
historical call would become conditioned on a future external result, even if
ownership remained assistant-owned. These records remain rejected as
`historical_tool_text_causal_reordering`; there is no attempt to guess chronology
or move text into reasoning. Whitespace-only content follows native trimming and
is allowed with an adaptation flag. A separate earlier assistant text message is
supported in its original order. Reasoning plus calls and multiple consecutive
results are supported and explicitly tested. Duplicate reasoning is used once;
conflicting representations and historical reasoning that native rendering omits
remain rejected. No meaningful source reasoning is silently discarded.

## Leading system stacks

Only consecutive **leading system** messages may be merged in the render copy,
using original content strings in order joined by exactly two newline characters.
This represents equal-priority instruction paragraphs in the target's single
initial-system block. The original source boundaries and snapshots remain intact.
The flag is `leading_system_merge:ordered_double_newline`. Source content is checked
before merging; no mixed system/developer priorities or later instructions are
moved, merged, or dropped. Extra system-message fields prevent the merge.
Native text/ID equivalence is checked against native rendering of the explicitly
adapted input, not claimed against the unmerged multi-system input.

## Thinking policy and evaluation

Missing thinking settings now use the verified native default **false**. Explicit
true/false settings are honored and conflicts rejected. Missing is recorded as
`thinking:native_default_false`, not relabeled as an explicit source false. Neither
the held-out response's reasoning nor prefix-fit convenience enables thinking.
The existing generator exposes both explicit thinking switches and does not supply
a verified Portal default. `preserve_thinking=True` remains the historical-reasoning
retention policy; native's guard can still omit some historical reasoning, which
continues to cause rejection rather than hidden loss.

For ordinary generation, the prompt is produced from adapted request history only,
with the native generation header and record-derived settings. Both text encoding
and native `tokenize=True` must agree. The logged final response is **not** target
model ground truth. Two different outcomes are reported:

* `strict_prefix_reason`: whether the native inference prompt exactly matches the
  logged full-sequence generation boundary, in characters and tokens.
* `evaluation_compatible`: whether a valid native inference prompt exists under
  this policy. An ordinary-generation strict-prefix difference is diagnostic, not
  rejection (`evaluation:native_inference_prefix_differs`).

This recovers native-valid tool-history prompts without pretending they match the
logged response. The full record still must pass structural safety/representation
checks; this is not an attempt to salvage every response-invalid record for inference.
Evaluation hash checks may inspect held-out data for manifest integrity, but no
held-out response content or reasoning constructs the prompt.

Explicit prefill and implicit assistant continuation retain strict native
`continue_final_message=True`, no second header, exact character boundary, and exact
token-prefix checks. Explicit prefill loss stays zero; ambiguous merged tokens or
empty-prefill failures remain rejected. Adjacent assistants are never blindly
concatenated as source data. The native template alone controls same-turn rendering.

## Token ownership and partial generations (unchanged)

Audit instrumentation marks actual template operations for message bodies, external
tool macros, thinking closers, and endings. Sentinels are removed before tokenizing;
stripped text must equal native text and token IDs must equal native tokenization.
No ownership is inferred by regex-scanning message content for special markers.
Whole-sequence fast-tokenizer offsets define spans; boundary-crossing tokens are
masked conservatively. External results and their delimiters always have loss zero.

System/user/tool-definition spans are zero; nonempty historical and final assistant
content, represented reasoning and generated calls are supervised. Empty historical
assistants retain context but not synthetic-ending loss. A model-generated terminal
`<|tool_response>` opener is distinct from an external response and is supervised
for completed calls; evaluation stops there before fabricated external results.
`length` removes the artificial final ending, and reasoning-only partials also omit
the synthetic thinking closer. No missing text is fabricated.

Literal special-token content remains rejected recursively in messages, reasoning,
arguments, results, tools, and source snapshots. No escaping/removal is introduced.
DFlash/DSpark anchor and contiguous-prefix behavior is unchanged. The existing
EAGLE-3 teacher-label/ownership alignment tests remain in the suite; v2.3 does not
change trainer loss logic.

## Leakage, eligibility, and cache provenance

All 409178 candidates receive outcomes without training-length truncation or target
weights. Context overflow is separate from structural compatibility. Exact full
rendered token duplicates across splits quarantine every member. Same-split exact
duplicates remain; source-row and session integrity are checked, with no split moves.

For eligible original train records, both **actual training-prefix** and **native
inference-prompt** hashes form the reference set. Both representations of held-out
records are checked against it (all four pairings). Prompt-only overlap excludes
clean evaluation, not training. Unrenderable rejected rows cannot receive native
full-token duplicate checks and are reported as such.

Compatibility counts are reported for every original split. In v2.3 the actual
`training_eligible.jsonl` contains **train rows only**, while
`evaluation_eligible.jsonl` contains **validation/test rows only**. Thus eligibility
counts are not directly comparable to v2.2's all-split eligibility count convention.
No token-budget subset or minimum-loss threshold has been selected.

Future Gemma V2 cache preparation requires `--training-eligibility-manifest` from a
complete matching validation. Only original train IDs are selected; full input hashes
are checked before training-length truncation. Old or incomplete manifests fail.
Cache provenance checks parser source identities, Transformers/tokenizers versions,
model config/tokenizer/template file hashes, source dataset hashes, and eligibility
manifest hash. Changes cause an explicit error, including missing Gemma provenance.
No cache or model forward was executed during this task.

## Outputs, evidence, and reproduction

Final output: `/data/starfish/deepspec/round4_deepspec_v2_validation_v23/`.
Previous v2.2 results and candidate files are unchanged. `stats.json` records hashes,
versions, command, timing, input checksum results, adaptation flags, strict-prefix
counts and compatibility/eligibility. `record_transitions.jsonl` and
`v22_v23_transitions.json` join source rows rather than estimating recovery from total
differences; reason tables use unique records per reason and may overlap.

From the repository (use a new output directory for a replay):

```bash
PYTHONPATH=. /data/starfish/envs/deepspec/bin/python scripts/data/diagnose_gemma4_v23.py \
  --candidate /data/starfish/deepspec/round4_deepspec_v2_candidate \
  --previous /data/starfish/deepspec/round4_deepspec_v2_validation_final \
  --output /data/starfish/deepspec/gemma4_v23_schema_diagnosis_REPRO.json
PYTHONPATH=. /data/starfish/envs/deepspec/bin/python scripts/data/test_gemma4_v2.py
PYTHONPATH=. /data/starfish/envs/deepspec/bin/python scripts/data/validate_gemma4_v2.py \
  --input-dir /data/starfish/deepspec/round4_deepspec_v2_candidate \
  --output-dir /data/starfish/deepspec/round4_deepspec_v2_validation_v23_REPRO \
  --model /data/models/google/gemma-4-31B-it --workers 8
PYTHONPATH=. /data/starfish/envs/deepspec/bin/python scripts/data/test_gemma4_v2.py \
  > /data/starfish/deepspec/round4_deepspec_v2_validation_v23_REPRO/regression_test_results.log 2>&1
PYTHONPATH=. /data/starfish/envs/deepspec/bin/python scripts/data/verify_gemma4_validation.py \
  --output-dir /data/starfish/deepspec/round4_deepspec_v2_validation_v23_REPRO \
  --v1-dir /data/starfish/deepspec/round4_deepspec_v1 \
  --model /data/models/google/gemma-4-31B-it
PYTHONPATH=. /data/starfish/envs/deepspec/bin/python scripts/data/compare_gemma4_v23.py \
  --previous /data/starfish/deepspec/round4_deepspec_v2_validation_final \
  --current /data/starfish/deepspec/round4_deepspec_v2_validation_v23_REPRO \
  --diagnosis /data/starfish/deepspec/gemma4_v23_schema_diagnosis_REPRO.json
```

The additional native-field/200-record ownership probe is reproducible with the
retained, hash-verified v2.2 code snapshot (no private data):

```bash
PYTHONPATH=. /data/starfish/envs/deepspec/bin/python scripts/data/probe_gemma4_v23.py \
  --candidate /data/starfish/deepspec/round4_deepspec_v2_candidate \
  --previous /data/starfish/deepspec/round4_deepspec_v2_validation_final \
  --diagnosis /data/starfish/deepspec/gemma4_v23_schema_diagnosis_REPRO.json \
  --baseline /data/starfish/deepspec/round4_deepspec_v2_validation_v23/baseline_gemma4_protocol_v22.py \
  --model /data/models/google/gemma-4-31B-it \
  --output-dir /data/starfish/deepspec/round4_deepspec_v2_validation_v23_REPRO
```

Run this probe before the comparison-report command above. It verifies the baseline
file against v2.2's recorded parser hash before executing it. Measured results are
saved in `native_probes_and_v22_regressions.json`, not inferred recovery claims.

Fixed later evaluation defaults remain seed 980406, temperature 1.0, max-new-tokens
2048, max-input-tokens 16384, confidence threshold 0, plus the V2 thinking policy
above. These separate runtime budgets do not redefine structural compatibility.
Do not run cache generation, profiling, training or tool execution solely on the
basis of these structural outcomes; use the corresponding manifest and separately
choose length, loss, capacity and runtime schema policies.
