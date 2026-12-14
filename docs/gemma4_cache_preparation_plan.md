# Gemma 4 v2.3: final eligibility and resource preflight plan

> **Execution update (2026-12-12):** The plan below is retained as historical
> planning context. Actual eight-H200 checks selected **4096**, not the provisional
> 8192: EAGLE-3 OOMed at 8K and 16K; FULL_SHARD+expandable-segments did not rescue 8K.
> The formal selection contains **380684 records / 16.59191 TiB**. See the
> [executed runtime report](/data/starfish/deepspec/round4_runtime_preflight_v23/runtime_report.md)
> for actual metrics, failures, verified manifest, and the authoritative full-cache
> command. The full cache and formal training have NOT been started.

## Status and recommendation

CPU analysis only. No final selection, target weights, cache, GPU forward/backward,
training, commit or push was performed. Future-command helpers were prepared;
only the CPU eligibility analysis was executed. Runtime helpers are syntax-checked,
**not runtime-certified**. Parser and compatibility policies are unchanged.

**Revise the previous storage-only 32K recommendation: start with a common 8192-token
complete-record cache, local batch size 1, subject to the resource preflight below.**
Use total loss >=2 as a cheap prefilter, then require at least one actual DFlash/DSpark
anchor and nonempty masks at all seven EAGLE-3 steps. The latter is a conservative
common-signal policy, not a mathematical need for seven supervised tokens.

At 8192 the metadata upper bound is **384882 records, 305606204 tokens, 17.93262 TiB**.
Exact final count depends on the future mask eligibility pass and is NOT certified
by the targeted sample. If 8192 fails resource preflight, use 4096: upper bound
380684 records, 16.59191 TiB. Do not silently truncate to meet memory limits.

32K remains a feasible **storage** envelope but not an unchanged three-trainer runtime
envelope. A 32K shared superset would need method-specific length/signal dataset views;
these views are not presently implemented. Merely changing config max_length does
not filter the cache reader. Do not generate the 32K superset assuming it is safe for
the current EAGLE-3 trainer.

## 1. Exact metadata threshold comparison (length <=32768)

Reused the 392346-row profiling index; all are original train eligible. Sizes include
64518 bytes/token and 56 bytes/index record, excluding small filesystem/JSON overhead.
Retention denominators: 392346 all train; 20011 tool-related; 91274 exact target-source.

| Minimum loss | Complete records | Tokens | Supervised tokens | TiB | Tool-related | Exact google/gemma-4-31B-it |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 392088 | 347944026 | 130794410 | 20.41695 | 19814 | 91266 |
| 2 | 387699 | 347863715 | 130790021 | 20.41224 | 19811 | 91262 |
| 7 | 338359 | 332522633 | 130627498 | 19.51204 | 19767 | 89578 |
| 14 | 294819 | 304798846 | 130184135 | 17.88524 | 19493 | 86677 |

All four fit 22 TiB, including a 5% planning reserve (20.9 TiB payload/index).
Lowering 14 to 2 recovers 92880 metadata candidates, 605886 supervised tokens,
318 tool-related and 4585 exact target-source records; this is not yet a count of
all-anchor-validated records.

| Original group | Full train pool | >=1 | >=2 | >=7 | >=14 |
|---|---:|---:|---:|---:|---:|
| chat/single | 333445 | 333384 | 328998 | 279704 | 236440 |
| chat/multi | 38890 | 38890 | 38890 | 38888 | 38886 |
| tool_chain/single | 2040 | 1845 | 1845 | 1845 | 1845 |
| tool_chain/multi | 57 | 57 | 57 | 57 | 57 |
| tool_used/single | 15343 | 15342 | 15342 | 15342 | 15097 |
| tool_used/multi | 209 | 209 | 209 | 209 | 209 |
| tools_offered/single | 2251 | 2250 | 2247 | 2204 | 2178 |
| tools_offered/multi | 111 | 111 | 111 | 110 | 107 |

## 2. Actual signal requirements

Sources: [anchor helpers](../deepspec/modeling/dspark/common.py),
[DSpark forward](../deepspec/modeling/dspark/gemma4/modeling.py),
[DSpark loss](../deepspec/modeling/dspark/loss.py),
[EAGLE-3 loss](../deepspec/modeling/eagle3/loss.py),
[cache collator](../deepspec/data/target_cache_dataset.py).

* DFlash and DSpark use the same sampler: anchor i is valid iff m[i] AND m[i+1],
  i < L-1. At most 512 distinct valid anchors are sampled; the tensor always has
  512 slots, including dummy masked slots. Total loss >=2 is necessary but not
  sufficient. One adjacent pair gives one useful predicted token. A full seven-target
  block needs eight consecutive supervised tokens including its anchor. Later
  labels stop at the first mask hole or sequence boundary (cumprod); no boundary
  crossing into external tool results is supervised. Overlapping sampled blocks
  can count a token more than once.
* EAGLE-3 has no sampled anchors. The current code applies two initial ownership
  shifts, then one per TTT step: step k uses m[2+k:] with zero padding (and attention
  validity). One correctly positioned token can contribute; contiguous spans and
  total loss >=7/14 are not required. All-zero steps produce zero weighted loss,
  but still consume logits computation. `local_mean` normalizes by B*L, not valid
  tokens, so extremely sparse-loss records have small gradient contributions.
* `min_loss_tokens=14` is a conservative cache-collator heuristic, not either
  trainer's mathematical or implementation requirement. It neither guarantees an
  anchor nor a full block. The existing loss denominators tolerate zero signal;
  wasting whole zero-signal batches should be prevented by eligibility.

### Targeted CPU evidence

[analyze_cache_eligibility.py](../scripts/data/analyze_cache_eligibility.py) rendered
**103 actual records** selected across observed original-group × loss-band × length-bin
strata (two per bucket), using the actual v2.3 parser. Full lengths, masks sums and
token hashes matched profiling for every sample. CPU-safe functions were extracted
verbatim by AST from the actual sampler/evaluator helpers, not a replacement model.
Of 99 sampled records with >=2 loss tokens, all had valid anchors; the four one-token
records had none. This is a targeted sample, NOT proof for all 387699 candidates.

Synthetic checks: one token => zero anchors; two adjacent => one anchor/one valid
target; fourteen isolated => zero anchors; eight contiguous => seven anchors and
one full seven-target block. EAGLE-3 masks remained valid for appropriately positioned
single tokens. No CUDA kernels were invoked.

Machine-readable results: `/data/starfish/deepspec/round4_cache_plan_v23/eligibility_analysis.json`.

## 3. Actual hardware and memory analysis

Observed: **8 × NVIDIA H200**, each **143771 MiB = 140.40 GiB**, 0 MiB used and 0%
utilization at inspection. Host available RAM ~1.889 TB decimal; no swap.
`df -B1 /data`: 30209666121728 bytes available (~27.476 TiB). Recheck before execution.
Eight independent target replicas are used, NOT tensor parallelism or pooled VRAM.

### Target cache generation

[prepare_target_cache.py](../scripts/data/prepare_target_cache.py) loads BF16 AutoModel
with SDPA, no gradients, no KV cache, no vocabulary projection, and captures five
decoder outputs plus final hidden state. No all-layer hidden-state return. Model
weights alone are roughly 58 GiB by 31B×2 arithmetic (not a measured allocation).
Target mixed sliding/global attention, MLP intermediates, attention backend and
hook retention govern peak memory. Global attention arithmetic remains quadratic
in length; fused SDPA can avoid materializing score matrices but backend fallback
must be measured. A single hypothetical dense 32-head 32K score tensor is 64 GiB
BF16 / 128 GiB FP32. Do not assume it is either always or never allocated.

The six cached BF16 hidden states alone total 0.492 GiB at 8K and 1.969 GiB at 32K
per record. Captured states coexist with their concatenation; intermediate copies
increase peak. Writer CPU conversion/queue also consumes host RAM. Default batch
size 32 is inappropriate for a long-sequence first run: explicitly use 1.

### DFlash / DSpark

Five draft layers; flex attention uses Q=512×7=3584 draft positions and K=L+3584.
Context projection and repeated context K/V grow with L; attention work grows
approximately Q×(L+Q), rather than dense L×L draft queries. Sampler sorting is
O(L log L). Padding or very few valid anchors does NOT reduce the fixed 3584 draft
query/logit slots. The frozen vocabulary head has V=262144.

At B=1, one 3584×V logits tensor is 1.75 GiB BF16 or 3.5 GiB FP32. DSpark computes
teacher logits, FP32 teacher/draft probabilities, L1 and confidence terms; transient
differences and softcap add more allocations. DFlash disables auxiliary loss/head
but its trainer still passes target_last_hidden_states, so the current forward
computes teacher logits and loss metrics still compute teacher/draft probabilities.
Do NOT budget DFlash as teacher-free CE-only memory.

Start **B=1, L<=8192, 512 anchors, block=7**, test 16K/32K separately if retaining
method-specific long-tail data is later desired. Reducing num_anchors to 128/256
is an available config knob reducing fixed logits/query cost but changes training
sampling; compare resources explicitly, do not silently change the experiment.

### EAGLE-3

One draft layer, seven TTT steps with DynamicCache. Each step processes L queries;
KV grows across TTT chunks and masks restrict causal/diagonal visibility. Sparse flex
attention avoids dense mask storage but not all computation or KV retention.
Hidden-state recurrence and loss accumulation retain all seven backward graphs.
Full-sequence vocabulary logits and FP32 teacher probabilities dominate:

| L, B=1 | One BF16 [L,V] | One FP32 [L,V] | Seven retained BF16 draft logits |
|---:|---:|---:|---:|
| 4096 | 2 GiB | 4 GiB | 14 GiB |
| 8192 | 4 GiB | 8 GiB | 28 GiB |
| 16384 | 8 GiB | 16 GiB | 56 GiB |
| 32768 | 16 GiB | 32 GiB | 112 GiB |

The fused loss retains detached logits storage and teacher probabilities, not a
full saved FP32 log-softmax. It still retains all seven BF16 logit tensors until
backward. At 32K, those plus one teacher probability tensor already require
**144 GiB**, exceeding a 140.40 GiB H200 before weights, optimizer, activations,
softcap, transient FP32 softmax, metrics, or gradients. Current 32K EAGLE-3 is not
a viable unmodified configuration. Metrics additionally materialize full FP32
draft probabilities; target probability padding can temporarily duplicate buffers.

Start **B=1, L<=4096**, then certify **8192** before common-cache approval. Treat
16K as an optional stress test, not the default; do not run the known-oversized 32K
EAGLE-3 case. Shorter TTT reduces memory but changes the algorithm/training target;
chunked projection/loss and activation checkpointing would require separate work.
GradientCheckpointingLayer classes exist, but the current trainer does not enable
checkpointing; cannot claim a working memory-control CLI for it.

### Shared batching and optimizer costs

BF16Optimizer maintains FP32 master trainable parameters plus Adam states and
temporary FP32 gradients. Frozen embeddings/head still occupy VRAM. Default
NO_SHARD replicates states across eight GPUs. Gradient accumulation (global 512,
B=1, eight ranks => 64 microsteps) increases effective batch, not per-microstep
capacity; the graph is backpropagated each microstep. It does not solve 32K logits.

CacheDataset has no length cap/view; CacheCollator pads to longest sample. The
StatelessResumableDistributedSampler uses shuffled permutations, **not length
bucketing**. Batch 1 avoids padding amplification. CPU workers prefetch four batches
each; CUDA prefetch holds a next GPU batch. At 32K each unpadded cached sample alone
is ~1.969 GiB; many workers/ranks cause considerable RAM and I/O pressure. Start
cache generation with two workers/rank and training with one or two, not many.

## 4. Selection and provenance

Prefer **original candidate train.jsonl + filtered eligibility manifest**, not a
duplicated JSONL. [EligibleTrainingDataset](../deepspec/data/gemma4_provenance.py)
actually scans original records, matches source_row, injects the full input hash,
and checks sibling stats.json parser/tool/runtime/tokenizer identities. It does not
require the manifest to contain the entire parent pool. It also does not itself
assert every manifest ID was found; the prepared selector does that explicitly.

[select_cache_manifest.py](../scripts/data/select_cache_manifest.py) is prepared,
**not executed**. It verifies profiling identities, joins metadata to the upstream
audit/manifest, scans original train only, filters complete length/total-loss, and
then verifies exact actual masks and token hashes. It emits no conversation text.
Its sibling stats.json is a byte-identical **parent validation** copy, not false
subset statistics; selection.json explicitly contains subset count, parent hash,
source hash, manifest hash and policy. Every accepted row retains source_row,
original line, split and full_hash. Rejected-signal rows receive metadata reasons.

The per-row mask pass is necessary to certify a newly introduced anchor rule:
the existing audit lacks masks. This is not another compatibility validation and
is not run now. Future cache preprocessing still verifies full hashes before any
length operation. Passing the unfiltered 392346 manifest would silently allow the
collator to truncate; therefore do not do that.

Cache index sample IDs are dense, not source_row. With no skipped selected rows,
their order matches selected original train order; retain selection manifest beside
cache provenance. Verify output num_samples equals selection.json.records. Existing
manifest source/eligibility hashes protect against stale parser/dataset reuse.

## 5. Future commands — DO NOT execute until preflight is approved

Run from the repository. These commands create new artifacts and load weights;
they are **a plan, not a record of executed work**. Never use torchrun around these
entry points: they already spawn one process per visible GPU.

```bash
export PYTHONPATH=.
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29531
PY=/data/starfish/envs/deepspec/bin/python
BASE=/data/starfish/deepspec

# Stage A: small metadata-only diagnostic selection, including near-bin upper tails.
$PY scripts/data/select_cache_manifest.py \
  --profile "$BASE/round4_token_profile_v23" \
  --validation "$BASE/round4_deepspec_v2_validation_v23" \
  --candidate "$BASE/round4_deepspec_v2_candidate" \
  --model /data/models/google/gemma-4-31B-it \
  --max-length 8192 --preflight --output-dir "$BASE/preflight_v23_selection_8k"

# Stage B: actual small cache, instrumented target forwards, eight independent ranks.
/usr/bin/time -v -o "$BASE/preflight_v23_target_8k.time" \
  "$PY" scripts/data/preflight_target_cache.py \
  --config config/dflash/dflash_gemma4_31b.py --opts data.max_length=8192 \
  --train-data-path "$BASE/round4_deepspec_v2_candidate/train.jsonl" \
  --training-eligibility-manifest "$BASE/preflight_v23_selection_8k/training_eligible.jsonl" \
  --output-dir "$BASE/preflight_v23_cache_8k" --min-loss-tokens 2 \
  --local-batch-size 1 --num-workers 2 --max-shard-bytes 68719476736 \
  > "$BASE/preflight_v23_target_8k.log" 2>&1

# CPU readback verifies every small-cache tensor and its original row correspondence.
$PY scripts/data/verify_preflight_cache.py \
  --cache "$BASE/preflight_v23_cache_8k" \
  --selection "$BASE/preflight_v23_selection_8k" \
  --train-jsonl "$BASE/round4_deepspec_v2_candidate/train.jsonl" \
  --model /data/models/google/gemma-4-31B-it

# Stage C: no training loop, no checkpoint/eval. Three disposable optimizer steps per shape.
for method in dflash dspark eagle3; do
  "$PY" scripts/resource_preflight.py \
    --config "config/$method/${method}_gemma4_31b.py" \
    --cache "$BASE/preflight_v23_cache_8k" --max-length 4096 \
    --selection "$BASE/preflight_v23_selection_8k" \
    --output "$BASE/preflight_v23_${method}_4k"
  "$PY" scripts/resource_preflight.py \
    --config "config/$method/${method}_gemma4_31b.py" \
    --cache "$BASE/preflight_v23_cache_8k" --max-length 8192 \
    --selection "$BASE/preflight_v23_selection_8k" \
    --output "$BASE/preflight_v23_${method}_8k"
done
```

The resource helper invokes actual trainers/FSDP/optimizer, chooses the longest
available record up to each requested bin, repeats shapes three times, records
loss/gradient norm/time/CUDA peaks, and models next-batch GPU residency. All ranks
use the same shape order to keep collective calls matched. It deliberately bypasses
train(), checkpoint callbacks and auto-evaluation. It does not measure production
DataLoader overlap; measure wall-cache-read and host RSS separately. First iterations
include compilation and optimizer-state allocation; use subsequent repetitions
for steady timing. These are resource checks, not model-quality experiments.

To inspect 16K/32K target and DFlash/DSpark resource limits, repeat Stage A/B with
32768 and new `_32k` output paths, then run resource_preflight with `--max-length
16384`/`32768` for DFlash/DSpark only. This is optional and not needed for an approved
8K common cache. Do not run 32K EAGLE-3 with the current code.

### Preflight invariants and measurements

1. Preflight selection uses train-only original rows, exact full hashes, complete
   sequences, valid adjacent anchors, nonempty seven shifted masks. Include tools,
   multi-turn, partial-output, short-loss and near-long-limit cases; inspect the
   diagnostic manifest coverage before GPU work (not all strata necessarily exist).
2. Every cache index shape/byte range matches protocol; num_samples equals selection
   count, layers exactly [5,17,29,41,58], BF16 hidden width 5376, IDs int32, masks
   uint8, provenance matches. Read every small-cache sample and compare IDs/masks
   to parser output; external-result loss remains zero. Compare sum(seq_len) and
   payload bytes against selection.json before accepting the writer.
3. Run `nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv -l 1`
   in a separate terminal for all ranks; `/usr/bin/time -v` measures process wall/RSS.
   Target wrapper logs per-forward tokens/sec, shape, peak allocated/reserved. Draft
   helper writes rank JSON with measured peaks, loss, gradient norm, read/step times.
4. Require no OOM/backend error/NaN, nonzero finite gradients, matching collective
   schedules, and peak reserved <85% of each GPU (~119.34 GiB). This is an explicit
   operating-headroom target, not a measured result. Confirm stable repeats; any
   failure blocks the corresponding length and triggers a shorter-length rerun.
5. Cache throughput: actual output payload bytes / end-to-end wall seconds (includes
   model loading/tokenization/fsync) and actual tokens / wall seconds. Also report
   target-only per-forward throughput after first-call warmup. For full-run ETA use
   measured shared-storage aggregate write throughput, NOT eight times single-GPU
   throughput. Report initial-load time separately. No throughput/ETA measured yet.

### Final selection and full cache (only after 8K preflight passes)

```bash
$PY scripts/data/select_cache_manifest.py \
  --profile "$BASE/round4_token_profile_v23" \
  --validation "$BASE/round4_deepspec_v2_validation_v23" \
  --candidate "$BASE/round4_deepspec_v2_candidate" \
  --model /data/models/google/gemma-4-31B-it \
  --max-length 8192 --output-dir "$BASE/round4_cache_selection_v23_8k_signal"

$PY scripts/data/prepare_target_cache.py \
  --config config/dflash/dflash_gemma4_31b.py --opts data.max_length=8192 \
  --train-data-path "$BASE/round4_deepspec_v2_candidate/train.jsonl" \
  --training-eligibility-manifest "$BASE/round4_cache_selection_v23_8k_signal/training_eligible.jsonl" \
  --output-dir "$BASE/round4_target_cache_v23_8k_signal" \
  --min-loss-tokens 2 --local-batch-size 1 --num-workers 2 \
  --max-shard-bytes 68719476736
```

Expected count is **selection.json.records**, at most 384882; not an asserted exact
384882. Upper storage ~17.933 TiB plus negligible index/metadata/block slack; ~287
fully packed 64-GiB shards minimum, additional rank/boundary tails. The writer does
not pad shards to 64 GiB and renames temporary shards, not duplicates their payload.
Eight ranks process contiguous record partitions, not equal token workloads; tail
imbalance can reduce utilization. Full cache is not resumable by simply rerunning
into a nonempty directory; failure recovery needs explicit planning. Preserve
headroom for checkpoints and preflight caches; do not delete them automatically.

All three training configs must point to this same <=8K complete-record cache;
set data.max_length=8192 consistently for provenance/intention, but understand it
is NOT a cache-time training filter. Use B=1, global batch=512 => accumulation64.
The same layers/parser/cache format are valid for all three losses. Method-specific
larger contexts would require a filtered index/dataset view or separate compatible
cache, and are outside this plan's implementation.

## Remaining blockers

* No GPU preflight was authorized/executed: actual peaks, throughput and 8K runtime
  fit remain unmeasured. H200 weight fit alone proves none of these.
* Exact common-anchor eligibility for the full pool is not in existing metadata.
  The 103-row check cannot certify its count; future selection performs the needed
  mask-only predicate pass during rendering. No final dataset exists yet.
* 32K EAGLE-3 requires a substantive memory redesign or different method settings;
  raising max_length or accumulation alone cannot fix retained full-vocabulary tensors.
* Existing training loader lacks bucketing and length/signal views; no fake config
  option is proposed. No automatic gradient checkpointing is enabled.
* Small clean tool-chain evaluation pools remain validation/test single=12/25,
  multi=0/1; no held-out records are borrowed, refilled or moved.
* New future-command helpers have only syntax/static checks; CPU analysis passed,
  but runtime helpers must be exercised in the explicit preflight before production.
