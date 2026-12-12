"""Post-validation invariants, real-row regressions, and private-text-free report."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import warnings

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from transformers import AutoTokenizer
from deepspec.data.parser import GeneralParser, TEMPLATE_REGISTRY, preprocess_record, render_chat_messages
from deepspec.data.gemma4_protocol import PARSER_VERSION, render_record

ROWS={377,404,580,27084,27089,27093,27087,643,649,644,646,647,648,1033,1034,1202,
      3487,3499,3523,4293,13517,15164,15173,1467,2781,3521,19112,47481}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--v1-dir',type=Path,required=True)
    p.add_argument('--model',required=True)
    a=p.parse_args(); root=Path(__file__).resolve().parents[2]
    stats=json.loads((a.output_dir/'stats.json').read_text())
    assert stats['status']=='complete' and stats['parser_version']==PARSER_VERSION
    assert hashlib.sha256((root/'deepspec/data/gemma4_protocol.py').read_bytes()).hexdigest()==stats['parser_sha256']
    assert all(stats['input_checksum_results'].values())
    assert hashlib.sha256((root/'deepspec/data/gemma4_tools.py').read_bytes()).hexdigest()==stats['tool_policy_sha256']
    assert stats['counts']['records']==409178
    assert not any(k.startswith('unexpected_') for k in stats['reasons'])
    found={};counts=collections.Counter();source_rows=set();invariants=0
    prompt_only=collections.Counter();heldout_overlap=collections.Counter()
    db=sqlite3.connect('file:'+str(a.output_dir/'audit.sqlite3')+'?mode=ro',uri=True)
    train_hashes={x for pair in db.execute('select trainprompt,prompt from train_sources') for x in pair if x is not None}
    with (a.output_dir/'compatibility_audit.jsonl').open() as f:
        for line in f:
            r=json.loads(line);counts[r['split']]+=1
            assert r['source_row'] not in source_rows
            source_rows.add(r['source_row'])
            expected_overlap=bool(r['prompt_hash'] in train_hashes or r['training_prompt_hash'] in train_hashes)
            assert r['prompt_overlap_with_train']==expected_overlap
            if r['evaluation_eligible']:assert r['split']!='train' and not expected_overlap and not r['session_overlap']
            if r['training_eligible']:assert r['split']=='train'
            if r['training_compatible']:
                assert r['invariants'] and all(r['invariants'].values())
                invariants+=1
            else:assert r['rejection_reasons']
            if r['evaluation_compatible']:
                assert r['prompt_hash'] and r['training_compatible']
            else:assert r['rejection_reasons'] or r['evaluation_reasons']
            if r['source_row'] in ROWS:
                found[str(r['source_row'])]={k:r[k] for k in ('split','training_compatible','evaluation_compatible','rejection_reasons','evaluation_reasons','invariants')}
            if r['split'] != 'train' and r['prompt_overlap_with_train']:
                heldout_overlap[r['split']]+=1
                if 'exact_cross_split_token_duplicate' not in r['rejection_reasons']:
                    prompt_only[r['split']]+=1
    assert counts=={'train':399260,'validation':4952,'test':4966}
    assert {int(k) for k in found}==ROWS
    assert not source_rows & {279,372,378}
    for filename,allowed in (('training_eligible.jsonl',{'train'}),('evaluation_eligible.jsonl',{'validation','test'})):
        with (a.output_dir/filename).open() as f:
            for line in f:assert json.loads(line)['split'] in allowed
    db.close()
    for row in (13517,15164,15173):
        assert not found[str(row)]['training_compatible']
    for row in (27084,27089,27093):
        assert found[str(row)]['training_compatible'] and found[str(row)]['evaluation_compatible']
    tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    legacy=GeneralParser(tokenizer,TEMPLATE_REGISTRY.get('gemma4'))
    v1=collections.Counter(); errors=collections.Counter()
    warnings.filterwarnings('ignore',message='System prompt from the sample.*')
    with (a.v1_dir/'train.jsonl').open() as f:
        for line in f:
            r=json.loads(line);m=r['conversations']
            group='multi_turn' if sum(x.get('role')=='assistant' for x in m)>1 else 'single_turn'
            if v1[group]>=50:continue
            if r.get('tools') or any(x.get('tool_calls') or x.get('reasoning') or x.get('reasoning_content') or x.get('provider_specific_fields') for x in m):continue
            if any(not isinstance(x.get('content'),str) or not x['content'] or x.get('role') not in ('user','assistant','system') for x in m):continue
            if any(x['role']=='system' for x in m[1:]):continue
            if any(t in x['content'] for x in m for t in tokenizer.all_special_tokens):continue
            try:
                old=legacy.parse(m,max_length=262144)
                new=preprocess_record(r,tokenizer,'gemma4',262144)
                assert all(torch.equal(old[k],new[k]) for k in old)
                old_text=render_chat_messages(tokenizer,legacy._prepare_render_messages(legacy.prepare_messages(m)),add_generation_prompt=False)
                assert render_record(r,tokenizer)['rendered_text']==old_text
            except Exception as e:
                errors[type(e).__name__]+=1
            v1[group]+=1
            if sum(v1.values())==100:break
    assert sum(v1.values())==100 and not errors, dict(errors)
    results=dict(status='passed',representative_v2_rows=found,quarantined_rows_absent=[279,372,378],
                 dual_prompt_leakage_verified=True,train_only_and_heldout_only_manifests_verified=True,
                 audited_records=sum(counts.values()),compatible_records_with_all_invariants=invariants,
                 v1_sampled_native_ids_and_masks_equal=dict(v1),v1_errors=dict(errors))
    stats['heldout_prompt_overlap_including_exact']=dict(heldout_overlap)
    stats['heldout_prompt_only_overlap_excluding_exact']=dict(prompt_only)
    stats['postvalidation']={k:v for k,v in results.items() if k!='representative_v2_rows'}
    code_files=['deepspec/data/gemma4_protocol.py','deepspec/data/gemma4_tools.py','deepspec/data/gemma4_provenance.py','deepspec/data/parser.py','deepspec/data/target_cache_dataset.py',
                'deepspec/eval/base_evaluator.py','deepspec/modeling/eagle3/loss.py','eval.py',
                'scripts/data/prepare_target_cache.py','scripts/data/validate_gemma4_v2.py',
                'scripts/data/test_gemma4_v2.py','scripts/data/verify_gemma4_validation.py']
    stats['implementation_hashes']={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in code_files}
    (a.output_dir/'stats.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False))
    with (a.output_dir/'real_record_regressions.json').open('x') as f:json.dump(results,f,indent=2)
    with (a.output_dir/'regression_test_results.log').open('a') as f:
        f.write('\nReal V2 regression cases: 28/28 accounted for; CPU-quarantined cases: 3/3 absent.\n')
        f.write('Real ordinary V1 comparisons: 50 single-turn + 50 multi-turn; IDs and masks equal.\n')
        f.write('All 409178 outcomes and all accepted-row invariants checked.\n')
    shutil.copyfile(root/'docs/gemma4_v2_parser_interface.md',a.output_dir/'parser_interface.md')
    def table(columns, rows):
        return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+['| '+' | '.join(str(v) for v in row)+' |' for row in rows])
    lines=['# Gemma 4 Dataset V2 final validation report','',
           f"Parser: **{PARSER_VERSION}**. Full run: **{stats['status']}**, **409178** candidate records.",
           'No weights loaded, target forward passes, caches, formal profiling, training, commits or pushes. Original splits and datasets unchanged.','',
           '## Compatibility and eligibility','',
           table(['Split','Candidate','Training compatible','Evaluation compatible','Clean evaluation eligible'],
                 [(s,d['records'],d['training_compatible'],d['evaluation_compatible'],d['evaluation_eligible']) for s,d in stats['by_split'].items()]),'',
           'Training eligibility has not selected a token budget or minimum-loss threshold. Use only train-split rows for training; manifests preserve split identity. Clean evaluation counts for held-out splits exclude prompt/session leakage.','',
           '## Rejection and evaluation reasons','',table(['Reason','Count (may overlap)'],stats['reasons'].items()),'',
           '## Conditional flags','',table(['Flag','Records','Training compatible','Evaluation compatible'],[(k,v['records'],v['training_compatible'],v['evaluation_compatible']) for k,v in stats['conditional_flags'].items()]),'',
           '## Tool and Gemma target-source retention','']
    retention=[('all tool-related',stats['by_group'].get('ALL_TOOL_RELATED',{}))]+[(k,v) for k,v in stats['by_model'].items() if 'gemma-4-31B-it' in k]
    lines += [table(['Source','Candidate','Training compatible','Evaluation compatible'],[(k,v.get('records',0),v.get('training_compatible',0),v.get('evaluation_compatible',0)) for k,v in retention]),'',
              '## Duplicate and leakage checks','']
    for k in ('duplicate_source_rows','cross_split_sequence_groups','cross_split_sessions','same_split_duplicate_excess','unrenderable_duplicate_check_unavailable'):
        lines.append(f'- {k}: {stats[k]}')
    lines.append(f'- Held-out prompt-only overlaps (exact full duplicates excluded): {dict(prompt_only)}')
    lines += ['', 'Exact cross-split conflicts quarantine every member. Same-split duplicates are retained. Prompt-only overlaps do not delete training data. Unrenderable rejected records cannot be checked for native-token duplicates; they are never eligible.','',
              '## Regression evidence','',
              '- Synthetic suite: see [test log](regression_test_results.log).',
              '- Actual V2: 28 representative rows accounted for, with acceptance/rejection assertions and accepted-row invariants; 3 quarantined rows absent.',
              '- V1: 100 ordinary real records (50 single-turn, 50 multi-turn) match legacy IDs and masks; synthetic ordinary multi-turn also passes. This is sampled compatibility, not a full V1 revalidation.',
              '- Full audit cardinality and invariants independently checked after the run.',
              '- Candidate SHA256SUMS: all entries verified before final processing.','',
              '## Implementation, limitations, and reproduction','',
              'See [parser interface and exact commands](parser_interface.md) for rendering instrumentation, reasoning adaptation, continuation, loss ownership, trainer alignment, all conditional-flag policies, fixed evaluation settings, unsupported cases and future profiling/cache requirements.',
              'Unresolved schema references/compositions, ambiguous native object fallbacks, causally reordered historical tool text, literal markers, later/mixed-priority instructions and native-omitted historical reasoning remain rejected. Native-omitted scalar constraints are accepted only for the documented local unconstrained sampling policy, not as certified provider strict-mode equivalence.',
              'V1 LiteLLM evaluator retains its legacy path for compatibility; V2 uses the shared provenance parser and a hash-checked clean eligibility manifest. Public benchmark behavior is unchanged.',
              'This is v2.3. The v2.2 output directory remains unchanged. See v23_comparison_report.md for unique transitions, diagnosis, and tool-chain recovery.', '',
              '## Files added or modified','',
              '- deepspec/data/gemma4_protocol.py (shared rendering and boundary implementation)',
              '- deepspec/data/parser.py (schema routing)',
              '- deepspec/data/target_cache_dataset.py and scripts/data/prepare_target_cache.py (cache provenance guard)',
              '- deepspec/eval/base_evaluator.py and eval.py (V2 clean-manifest evaluator)',
              '- deepspec/modeling/eagle3/loss.py (teacher-label ownership alignment)',
              '- scripts/data/validate_gemma4_v2.py, test_gemma4_v2.py, verify_gemma4_validation.py',
              '- docs/gemma4_v2_parser_interface.md',
              '- Existing untracked scripts/data/profile_litellm_tokens.py was not edited or executed.']
    with (a.output_dir/'final_report.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps({'status':'passed','v2_rows':len(found),'v1_equal':dict(v1),'audit_records':sum(counts.values())}))


if __name__=='__main__':main()
