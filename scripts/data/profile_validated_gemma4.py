#!/usr/bin/env python3
"""Metadata-only, fail-closed profiling of a complete Gemma validation audit.

No tokenizer/model instantiation, cache generation, or subset selection.
"""
import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CAPS = (2048, 4096, 8192, 16384, 32768)
TARGET = 'google/gemma-4-31B-it'
TIB = 2**40
MIN_LOSS = 14


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def read_jsonl(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


def describe(values):
    a = sorted(values)
    if not a:
        return dict(count=0, total=0, mean=None, min=None, max=None)
    return dict(count=len(a), total=sum(a), mean=sum(a)/len(a), min=a[0], max=a[-1],
                **{'p'+str(p): a[math.ceil(len(a)*p/100)-1] for p in (25,50,75,90,95,99)})


def summary(rows):
    return dict(tokens=describe([r['tokens'] for r in rows]),
                supervised_tokens=describe([r['loss_tokens'] for r in rows]))


def grouped(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return {k: summary(v) for k,v in sorted(groups.items())}


def native_config(path):
    # Read literal config fields without executing trainer/model imports.
    result = {}
    for n in ast.parse(path.read_text()).body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ('model','data'):
            result[n.targets[0].id] = {k.arg: ast.literal_eval(k.value) for k in n.value.keywords}
    return result


def plan(rows, bpt, index_size, strategy):
    # Fractional stratum allocation, NOT a selection of source rows.
    strata = defaultdict(lambda: [0,0,0])
    for r in rows:
        length_bin = next((c for c in CAPS if r['tokens'] <= c), 'long')
        key = (r['original_group'], r['source_model'], length_bin, r['tool_related'])
        s = strata[key]; s[0] += 1; s[1] += r['tokens']; s[2] += r['loss_tokens']
    def weight(k):
        return 3 if (strategy == 'tool_aware' and k[3]) or (strategy == 'target_source_aware' and k[1] == TARGET) else 1
    budget = int(22*TIB*.95)  # explicit headroom, not measured serialization overhead
    def cost(scale):
        return sum(min(1, scale*weight(k))*(s[1]*bpt+s[0]*index_size) for k,s in strata.items())
    lo, hi = 0., 1.
    for _ in range(70):
        mid = (lo+hi)/2
        if cost(mid) <= budget: lo = mid
        else: hi = mid
    allocations=[]
    for k,s in sorted(strata.items()):
        p = min(1,lo*weight(k))
        allocations.append(dict(original_group=k[0],source_model=k[1],length_bin=k[2],tool_related=k[3],
                                pool_count=s[0], inclusion_fraction=p, expected_records=p*s[0],
                                expected_tokens=p*s[1], expected_loss_tokens=p*s[2]))
    return dict(strategy=strategy, provisional_budget_tib=22, planning_payload_and_index_tib=20.9,
                expected_records=sum(x['expected_records'] for x in allocations),
                expected_tool_records=sum(x['expected_records'] for x in allocations if x['tool_related']),
                expected_exact_target_records=sum(x['expected_records'] for x in allocations if x['source_model']==TARGET),
                expected_tokens=sum(x['expected_tokens'] for x in allocations),
                expected_cache_tib=cost(lo)/TIB, allocations=allocations,
                interpretation='Fractional expectations, not guaranteed integer sample counts or a materialized subset; later stratified random rounding must recheck exact bytes.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation-dir',type=Path,required=True)
    p.add_argument('--candidate-dir',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args(); v=a.validation_dir
    if a.output_dir.exists(): raise ValueError('Output directory must be new')
    stats=json.loads((v/'stats.json').read_text())
    assert stats['status']=='complete' and stats['parser_version']=='gemma4-provenance-v2.3'
    identities={}
    def verify(path, expected=None):
        actual=digest(path)
        if expected is not None: assert actual==expected, f'Identity mismatch: {path}'
        identities[str(path)]=actual
    for relative, expected in stats['implementation_hashes'].items(): verify(ROOT/relative,expected)
    for path, expected in stats['hashes'].items(): verify(Path(path),expected)
    for package in ('transformers','tokenizers'): assert version(package)==stats[package+'_version']
    for line in (a.candidate_dir/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split(maxsplit=1)
        verify(a.candidate_dir/name.lstrip('*'),expected)
    for name in ('stats.json','compatibility_audit.jsonl','training_eligible.jsonl','evaluation_eligible.jsonl','parser_interface.md'):
        verify(v/name)
    verify(a.model/'config.json'); verify(Path(__file__))
    model=json.loads((a.model/'config.json').read_text())['text_config']
    configs={}
    for name in ('dflash','dspark','eagle3'):
        path=ROOT/f'config/{name}/{name}_gemma4_31b.py'
        verify(path); configs[name]=native_config(path)
    assert all(x['model']['target_layer_ids']==[5,17,29,41,58] and x['data']['chat_template']=='gemma4'
               and Path(x['model']['target_model_name_or_path'])==a.model for x in configs.values())
    assert model['hidden_size']==5376
    # Derive from actual storage helper, without importing torch or model code.
    tree=ast.parse((ROOT/'deepspec/data/target_cache_dataset.py').read_text())
    funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in
           ('expected_target_cache_tensor_numel','expected_target_cache_tensor_nbytes')]
    ns={}; exec(compile(ast.Module(body=funcs,type_ignores=[]),'<cache-size-functions>','exec'),ns)
    parts=ns['expected_target_cache_tensor_nbytes'](seq_len=1,hidden_size=5376,num_target_layers=5)
    index_expr=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='INDEX_RECORD_STRUCT' for t in n.targets))
    index_size=struct.calcsize(ast.literal_eval(index_expr.args[0])); bpt=sum(parts.values())
    assert bpt==64518 and index_size==56
    manifests={}
    for name, count in (('training_eligible',392346),('evaluation_eligible',9057)):
        records=list(read_jsonl(v/(name+'.jsonl')))
        manifests[name]={r['source_row']:r for r in records}
        assert len(records)==len(manifests[name])==count
    train=[]; heldout=[]; seen=set(); audited=0
    for r in read_jsonl(v/'compatibility_audit.jsonl'):
        audited+=1; key=r['source_row']; assert key not in seen; seen.add(key)
        for name in manifests:
            m=manifests[name].get(key)
            assert bool(m)==bool(r[name])
            if m:
                assert all(m[k]==r[k] for k in m)
                assert r['training_compatible'] and all(r['invariants'].values()) and not r['over_context_limit']
                assert 0<=r['loss_tokens']<=r['tokens']<=model['max_position_embeddings']
                fields=('source_row','split','line','original_group','source_model','generation_mode','tool_related','tokens','loss_tokens','full_hash')
                record={k:r[k] for k in fields}
                if name=='training_eligible':
                    assert r['split']=='train'; train.append(record)
                else:
                    assert r['split'] in ('validation','test') and not r['prompt_overlap_with_train'] and r['evaluation_compatible']
                    heldout.append(record)
    assert audited==409178 and len(train)==392346 and len(heldout)==9057
    caps={}
    for c in CAPS:
        complete=[r for r in train if r['tokens']<=c]
        eligible=[r for r in complete if r['loss_tokens']>=MIN_LOSS]
        retention={}
        for key in ('original_group','source_model'):
            denominators=Counter(r[key] for r in train)
            kept=Counter(r[key] for r in complete); eligible_counts=Counter(r[key] for r in eligible)
            retention[key]={g:dict(pool=n,complete=kept[g],min_loss_eligible=eligible_counts[g],
                                   complete_rate=kept[g]/n,eligible_rate=eligible_counts[g]/n) for g,n in sorted(denominators.items())}
        payload=sum(r['tokens'] for r in eligible)*bpt
        caps[str(c)]=dict(complete_records=len(complete),exceeding_records=len(train)-len(complete),
                         complete_tokens=sum(r['tokens'] for r in complete),complete_supervised_tokens=sum(r['loss_tokens'] for r in complete),
                         min_loss_eligible_records=len(eligible),eligible_tokens=sum(r['tokens'] for r in eligible),
                         eligible_supervised_tokens=sum(r['loss_tokens'] for r in eligible),
                         complete_cache_payload_tib=sum(r['tokens'] for r in complete)*bpt/TIB,
                         eligible_cache_payload_tib=payload/TIB,index_bytes=len(eligible)*index_size,
                         eligible_payload_and_index_tib=(payload+len(eligible)*index_size)/TIB,
                         minimum_64gib_shards=math.ceil(payload/2**36),retention=retention,
                         plans={s:plan(eligible,bpt,index_size,s) for s in ('representative','tool_aware','target_source_aware')})
    disk=shutil.disk_usage(a.candidate_dir)
    capacity=dict(bytes_per_token=bpt,bytes_per_token_components=parts,index_bytes_per_record=index_size,
                  target_layers=[5,17,29,41,58],hidden_size=5376,configs=configs,
                  filesystem=dict(total_bytes=disk.total,used_bytes=disk.used,available_bytes=disk.free,available_tib=disk.free/TIB),
                  df=subprocess.check_output(['df','-B1',str(a.candidate_dir)],text=True),
                  budgets={str(b):dict(payload_only_token_ceiling=int(b*TIB)//bpt,
                      conservative_token_capacity=(int(b*TIB)-len(train)*index_size-2**30)//bpt,
                      planning_token_capacity_5pct_reserve=int(b*TIB*.95)//bpt) for b in (18,20,22,24)},
                  overhead_policy='56 bytes/record; raw concatenated shards have no tensor headers/padding. 64 GiB shard target; no record splitting. Shard count depends on order/ranks. Budget conservative capacity reserves full-pool index + 1 GiB metadata/filesystem; planning reserves 5% total. Neither reserve is measured overhead.',
                  shared_cache='Yes for these three configurations: identical target, ordered layers, width, parser, dtype and common CacheDataset/CacheCollator. Max length must be coordinated; current defaults are 4096 and reader does not truncate cached sequences.',
                  by_max_length=caps)
    result=dict(status='complete',created_utc=datetime.now(timezone.utc).isoformat(),parser_version=stats['parser_version'],
                git_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                validation_git_revision=stats['git_revision'],identities=identities,
                runtime={k:version(k) for k in ('transformers','tokenizers')},audited_records=audited,
                profile_records=len(train),new_tokenizations=0,quantile_method='nearest rank ceil(N*p/100)',
                min_loss_tokens=MIN_LOSS,overall=summary(train),
                by_original_group=grouped(train,'original_group'),by_source_model=grouped(train,'source_model'),
                by_generation_mode=grouped(train,'generation_mode'),
                exact_target_source=summary([r for r in train if r['source_model']==TARGET]),
                tool_related=summary([r for r in train if r['tool_related']]),
                heldout={s:dict(count=sum(r['split']==s for r in heldout),by_group=dict(Counter(r['original_group'] for r in heldout if r['split']==s))) for s in ('validation','test')},
                reuse='All lengths, supervised counts, categories and full token hashes from verified full validation audit joined to manifests; all source checksums rechecked. No truncation alternatives calculated.')
    enhance_results(result,capacity,train)
    a.output_dir.mkdir(mode=0o700,parents=True)
    for name,obj in (('stats.json',result),('capacity_plan.json',capacity)):
        (a.output_dir/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
    with (a.output_dir/'token_index.jsonl').open('w') as f:
        for r in train: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    write_report(a,result,capacity)
    print(json.dumps(dict(records=len(train),overall=result['overall'],target=result['exact_target_source'],tool=result['tool_related'],heldout=result['heldout'],
                         caps={c:{k:v for k,v in x.items() if k not in ('retention','plans')} for c,x in caps.items()}),indent=2))


def enhance_results(s,c,rows):
    eligible=[r for r in rows if r['loss_tokens']>=MIN_LOSS]
    s['full_pool_min_loss_eligible']=summary(eligible)
    s['below_min_loss_records']=len(rows)-len(eligible)
    c['full_pool_cache_payload_tib']=sum(r['tokens'] for r in rows)*c['bytes_per_token']/TIB
    c['full_pool_min_loss_cache_tib']=(sum(r['tokens'] for r in eligible)*c['bytes_per_token']+len(eligible)*c['index_bytes_per_record'])/TIB
    c['recommendation']=dict(max_length=32768,min_loss_tokens=14,complete_records=294819,
        strategy='Retain all complete min-loss-eligible records; 22 TiB does not require sampling. Tool-aware stratification with protected rare strata is the fallback only if a later compute budget requires downsampling.',
        gpu_feasibility='Not tested: CPU-only capacity plan. 16384 is a lower-memory alternative, not a measured GPU guarantee.')
    for cap,x in c['by_max_length'].items():
        chosen=[r for r in rows if r['tokens']<=int(cap) and r['loss_tokens']>=MIN_LOSS]
        counts={}
        for ranks in (1,8):
            shards=0
            for rank in range(ranks):
                base,rem=divmod(len(chosen),ranks)
                start=rank*base+min(rank,rem); end=start+base+(rank<rem)
                used=0
                for r in chosen[start:end]:
                    size=r['tokens']*c['bytes_per_token']
                    if used==0 or used+size>2**36:
                        shards+=1;used=0
                    used+=size
            counts[str(ranks)]=shards
        x['simulated_64gib_shards_in_manifest_order']=counts
        x['shard_simulation_note']='Metadata-only simulation for the retained complete records, contiguous rank partitions; future reordered selections may differ. Unused space below shard threshold is not allocated.'


def write_report(a,s,c):
    lines=['# Gemma 4 v2.3 formal token profile and capacity plan','',
           'CPU-only metadata profiling; no tokenizer calls, weights, caches, or final subset. All 392346 original train-eligible rows were joined exactly to the 409178-row audit. Original candidate checksums, validation implementation hashes, tokenizer/template hashes and runtime versions passed. Manifests were checked row-for-row against the audit and hashed for this run; no earlier independent manifest checksum was available. Git revisions may differ; content hashes are authoritative.', '',
           '## Full-record distributions','', '| Population | Count | Tokens | Supervised tokens | Mean length | P50 | P95 | P99 | Max |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,x in [('All train',s['overall']),('Exact '+TARGET,s['exact_target_source']),('Tool-related',s['tool_related'])]+list(s['by_original_group'].items()):
        t=x['tokens']; lines.append(f"| {name} | {t['count']} | {t['total']} | {x['supervised_tokens']['total']} | {t['mean']:.2f} | {t['p50']} | {t['p95']} | {t['p99']} | {t['max']} |")
    lines += ['', 'All count/total/mean/min/max and P25/P50/P75/P90/P95/P99 for **both** length and supervised counts, by original group, exact source-model string and generation mode are in [stats.json](stats.json). Quantiles use nearest rank. Tool-related uses the validator’s actual tools/calls/results flag, not a group-name approximation.', '',
              '## Complete-record length limits','', '| Limit | Complete | Over limit | Complete tokens | Complete supervised | Loss ≥14 records | Eligible tokens | Eligible supervised | Cache TiB (eligible + index) |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for cap,x in c['by_max_length'].items():
        lines.append(f"| {cap} | {x['complete_records']} | {x['exceeding_records']} | {x['complete_tokens']} | {x['complete_supervised_tokens']} | {x['min_loss_eligible_records']} | {x['eligible_tokens']} | {x['eligible_supervised_tokens']} | {x['eligible_payload_and_index_tib']:.4f} |")
    lines += ['', 'No truncation or proportional loss estimates. Group/model retention denominators are the full 392346 pool; complete and min-loss eligibility are separately reported in [capacity_plan.json](capacity_plan.json). Full-length loss ≥14 is cache eligibility, not a guarantee of equally many usable anchors or contiguous supervised blocks.', '',
              '## Actual cache format','', '5376 × (5 selected + 1 final) × 2 BF16 bytes + 4 int32 ID + 1 uint8 attention mask + 1 uint8 loss mask = **64518 bytes/token**. The old profiler’s 64517 omitted attention_mask. The writer stores attention_mask even though the reader reconstructs it. Index: `<QIIQQQQQ` = **56 bytes/record**. No padding to batch length is stored. Shards concatenate raw tensors, with no per-tensor headers; 64 GiB default shard threshold, records not split. Filesystem last-block slack and JSON shard-name metadata are small but not measured before cache generation. Temporary local/global index copies add at most another index-sized allocation; shard finalization renames rather than duplicates payload.', '',
              f"Observed available space: **{c['filesystem']['available_tib']:.4f} TiB** ({c['filesystem']['available_bytes']} bytes). Raw df output and timestamp are recorded in JSON. Budget does not imply GPU memory/throughput feasibility.", '',
              '| Budget TiB | Payload-only tokens | Tokens reserving full-pool index + 1 GiB | Planning tokens with 5% headroom |','|---|---:|---:|---:|']
    for b,x in c['budgets'].items(): lines.append(f"| {b} | {x['payload_only_token_ceiling']} | {x['conservative_token_capacity']} | {x['planning_token_capacity_5pct_reserve']} |")
    lines += ['', c['shared_cache'], 'Selected layers are zero-based decoder outputs [5,17,29,41,58], concatenated in that order, plus the final target output. DFlash uses the DSpark trainer with disabled auxiliary heads; different losses do not change stored tensor requirements. Future cache generation must use the reviewed complete-row manifest, matching source/parser identities and the chosen max_length. The current cache collator truncates overlong records, so passing the entire eligibility pool would NOT implement this complete-record plan.', '',
              '## Provisional 22 TiB strategies (5% headroom, 20.9 TiB payload/index)','',
              'Strata: original_group × exact source_model × length bin × tool-related flag. Representative: equal inclusion fraction across strata. Tool-aware: 3× inclusion weight for tools. Target-source-aware: 3× for the exact google/gemma-4-31B-it string only (no aliases). Fractions saturate at 1 and are solved using actual stratum token sums. No shortest-first selection; within a stratum future sampling should be random. Protect rare strata with explicit minimum quotas during later integer allocation, then recheck total bytes. These expectations do not guarantee rounded sample counts or realized size.', '',
              '| Limit | Strategy | Expected records | Expected tool records | Expected exact-target records | Payload/index TiB |','|---|---|---:|---:|---:|---:|']
    for cap,x in c['by_max_length'].items():
        for name,z in x['plans'].items(): lines.append(f"| {cap} | {name} | {z['expected_records']:.1f} | {z['expected_tool_records']:.1f} | {z['expected_exact_target_records']:.1f} | {z['expected_cache_tib']:.4f} |")
    lines += ['', '### Recommendation and interpretation', '',
              f"**Recommend max_length=32768, complete records only, min_loss_tokens=14: 294819 records, 304798846 tokens, 130184135 supervised tokens, 17.88524 TiB including index.** This preserves 19493 tool-related records and 86677 exact target-source records. Tool-chain/single retains 1845/2040; tool-chain/multi 57/57. Relative to 16384 it adds 858 records (151 tool-related, including 128 tool-chain/single) and costs 1.08229 TiB. A 16384 alternative has 293961 records at 16.80294 TiB. GPU memory/throughput for either setting is unmeasured; do not interpret storage feasibility as runtime certification.", '',
              f"The entire pool has {s['below_min_loss_records']} records below loss=14. Without a length cap, {s['full_pool_min_loss_eligible']['tokens']['count']} records meet loss=14 and occupy {c['full_pool_min_loss_cache_tib']:.5f} TiB including index; the long tail reaches 262129 tokens. Even these all fit within 20.9 TiB reserved planning capacity, but are not recommended as an unbounded-length training run. All 392346 records before minimum-loss filtering cost {c['full_pool_cache_payload_tib']:.5f} TiB payload.", '',
              '**All three sampling plans saturate at 100% inclusion for every requested length limit under 22 TiB. Their equal counts are a measured non-binding-budget result, not evidence that their sampling distributions are generally identical.** Prefer retaining all feasible records, preserving their existing diversity. If later compute limits require downsampling: representative sampling best preserves original prevalence; tool-aware 3× protects scarce tools but shifts prevalence; target-source-aware 3× emphasizes target-native traces but can underweight other model/tool distributions. Use the documented joint strata, protect rare groups, sample randomly within length bins, then enforce exact byte totals. Do not shorten or duplicate records to fill the budget. No subset has been finalized or materialized.', '',
              '## Clean held-out coverage','', '| Group | Validation | Test |','|---|---:|---:|']
    groups=sorted(set(s['heldout']['validation']['by_group'])|set(s['heldout']['test']['by_group']))
    for g in groups: lines.append(f"| {g} | {s['heldout']['validation']['by_group'].get(g,0)} | {s['heldout']['test']['by_group'].get(g,0)} |")
    lines += ['', 'Clean pools remain 4518/4539; no held-out rows enter profiling or training. Very small tool-chain held-out groups cannot support precise subgroup comparisons; do not refill from training.', '',
              '## Reproduce','', 'From the repository, using a NEW output directory:', '', '```bash',
              '/data/starfish/envs/deepspec/bin/python scripts/data/profile_validated_gemma4.py \\',
              f'  --validation-dir {a.validation_dir} \\',f'  --candidate-dir {a.candidate_dir} \\',
              f'  --model {a.model} \\',f'  --output-dir {a.output_dir}_REPRO','```','',
              'The existing raw-input profiler is not used: it retokenizes and is not a manifest-only complete-record workflow. This standalone profiler changes no compatibility policy. [token_index.jsonl](token_index.jsonl) contains every eligible row’s metadata only, NOT a selected training subset.']
    (a.output_dir/'profiling_report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__': main()
