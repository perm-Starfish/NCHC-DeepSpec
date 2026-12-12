"""Compare final per-record decisions, not aggregate subtraction estimates."""
import argparse
import collections
import json
from pathlib import Path
import shutil
import sqlite3


def main():
    p=argparse.ArgumentParser();p.add_argument('--previous',type=Path,required=True);p.add_argument('--current',type=Path,required=True);p.add_argument('--diagnosis',type=Path,required=True)
    a=p.parse_args();oldstats=json.loads((a.previous/'stats.json').read_text());newstats=json.loads((a.current/'stats.json').read_text())
    assert oldstats['status']==newstats['status']=='complete'
    db=sqlite3.connect(a.current/'transitions.sqlite3');db.execute('create table old (row integer primary key, payload text)')
    affected_cross={key:collections.Counter() for key in ('by_split','by_group','by_model')}
    with (a.previous/'compatibility_audit.jsonl').open() as f:
        for line in f:
            r=json.loads(line);db.execute('insert into old values (?,?)',(r['source_row'],line))
            if set(r['rejection_reasons']) & {'unsupported_tool_schema_fields','unsupported_tool_definition'}:
                for label,key in (('by_split','split'),('by_group','original_group'),('by_model','source_model')):affected_cross[label][r[key]]+=1
    db.commit();counts=collections.Counter();tables={};token_changes=collections.Counter()
    with (a.current/'record_transitions.jsonl').open('x') as out,(a.current/'compatibility_audit.jsonl').open() as f:
        for line in f:
            r=json.loads(line);old=json.loads(db.execute('select payload from old where row=?',(r['source_row'],)).fetchone()[0])
            assert old['split']==r['split'] and old['session_key']==r['session_key']
            record={k:r[k] for k in ('source_row','split','original_group','source_model')}
            for kind in ('training','evaluation'):
                key=kind+'_compatible';before=bool(old[key]);after=bool(r[key])
                state='retained' if before and after else 'recovered' if after else 'newly_rejected' if before else 'still_rejected'
                label=kind+'_'+state;counts[label]+=1;record[kind]=state
                if state in ('recovered','newly_rejected'):
                    table=tables.setdefault(label,{k:collections.Counter() for k in ('by_split','by_group','by_model','by_reason')})
                    table['by_split'][r['split']]+=1;table['by_group'][r['original_group']]+=1;table['by_model'][r['source_model']]+=1
                    reasons=(old['rejection_reasons']+old['evaluation_reasons']) if state=='recovered' else (r['rejection_reasons']+r['evaluation_reasons'])
                    table['by_reason'].update(set(reasons))
            if old['training_compatible'] and r['training_compatible']:
                changed=old['full_hash']!=r['full_hash']
                token_changes['changed' if changed else 'unchanged']+=1
                if changed:
                    assert 'thinking:native_default_false' in r['adaptation_flags'], 'Undocumented accepted-input token change'
                    token_changes['documented_native_default_false']+=1
            record['old_reasons']=old['rejection_reasons']+old['evaluation_reasons']
            record['new_reasons']=r['rejection_reasons']+r['evaluation_reasons']
            out.write(json.dumps(record,ensure_ascii=False)+'\n')
    assert sum(counts[k] for k in counts if k.startswith('training_'))==409178
    result=dict(unique_transitions=counts,breakdowns=tables,both_training_accepted_token_hashes=token_changes,
        reason_semantics='Unique records per reason; reason tables overlap. Recovery reason is previous first rejection, not proof of isolated causal attribution.')
    with (a.current/'v22_v23_transitions.json').open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False)
    diagnosis=json.loads(a.diagnosis.read_text())
    diagnosis['affected_cross_tabs']=affected_cross
    with (a.current/'schema_field_diagnosis.json').open('x') as f:json.dump(diagnosis,f,indent=2,ensure_ascii=False)
    probe_results=json.loads((a.current/'native_probes_and_v22_regressions.json').read_text())
    def field_row(label,entry):
        key=label.rsplit(' / ',1)[1]
        if key in {'default','title','description','example','examples','$schema'}:category='metadata'
        elif key in {'$defs','$ref','defs','definitions','anyOf','oneOf','allOf','any_of','if','then','not','const'}:category='reference/composition/essential constraint'
        elif key.startswith('<') or key in {'items','x-nullable','optional'}:category='structure/type/unsupported extension'
        else:category='scalar/runtime constraint'
        probe=probe_results['native_field_probes'].get(label)
        observation='not a removable field' if probe is None else 'omitted in observed full-tool context' if probe.get('native_text_unchanged') else 'visible in observed full-tool context'
        return label,entry['records'],category,observation
    def table(cols,rows):return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(str(v) for v in row)+' |' for row in rows])
    lines=['# Gemma 4 v2.2 → v2.3 actual validation comparison','',
        'Both runs contain all 409178 original candidates. Counts below are joined by source_row; splits and session keys are asserted unchanged.','',
        '## Unique transitions','',table(['Transition','Records'],counts.items()),'',
        '## Tool and tool-chain retention','',table(['Group','Candidates','v2.2 train','v2.3 train','v2.2 eval','v2.3 native eval'],
            [(g,newstats['by_group'][g]['records'],oldstats['by_group'][g]['training_compatible'],newstats['by_group'][g]['training_compatible'],oldstats['by_group'][g]['evaluation_compatible'],newstats['by_group'][g]['evaluation_compatible']) for g in ('ALL_TOOL_RELATED','tool_chain/single','tool_chain/multi')]),'',
        '## Original schema rejection inventory','',f"{diagnosis['affected_records']} unique v2.2 rejected records. Counts are unique records per structural path/key; paths use * rather than private parameter names. Full split/group/model cross-tabs are in schema_field_diagnosis.json.",'',
        table(['Structural path / field','Unique affected records','Category','Native probe'],[field_row(k,v) for k,v in sorted(diagnosis['fields'].items(),key=lambda x:-x[1]['records'])]),'',
        '## Native behavior evidence','',
        'Native differential probes on real tools are in native_probes_and_v22_regressions.json. Private rendered strings never leave the process. One observed instance per path/key is compared with that key omitted in a diagnostic copy; this is not a dataset transformation. Synthetic tests cover representative context-sensitive cases.',
        'Property-level default/title and numeric/length bounds are omitted. Root description and tool/function strict are omitted. Array items keys are serialized and can remain visible. References/compositions may render without exceptions yet lose essential type information and remain rejected. See parser_interface.md for the field-by-field policy and inference assumptions.','',
        '## Thinking, strict prefixes, and evaluation','',
        f"Source settings: {dict(diagnosis['source_thinking_settings'])}. Missing now means native false, not inferred source behavior. Explicit settings remain honored; logged final reasoning never enables prompt thinking.",
        f"Strict-prefix diagnostics: {newstats['strict_prefix_reasons']}. Ordinary native inference eligibility is independent of strict logged-response prefix equality. Explicit prefill and implicit continuation still require exact boundaries.",
        f"v2.2 tool_chain/single failure breakdown: {dict(diagnosis['tool_chain_single_v22_reasons'])}.",
        f"Both-training-accepted token comparison: {dict(token_changes)}. Changed hashes require the documented thinking-default adaptation flag; sampled ownership tests compare full supervised-token sequences against the hash-verified frozen v2.2 parser.",'']
    lines += ['## Sampled ownership regression','',table(['Check','Records'],probe_results['comparisons'].items()),'']
    for label,groups in tables.items():
        lines += ['## '+label,'',table(['Split','Records'],groups['by_split'].items()),'',table(['Original group','Records'],groups['by_group'].items()),'',table(['Reason (overlapping)','Records'],groups['by_reason'].items()),'']
    lines += ['## Integrity and deliverables','',
        f"Exact cross-split groups: {newstats['cross_split_sequence_groups']}; quarantined members: {newstats['reasons'].get('exact_cross_split_token_duplicate',0)}. Session overlap: {newstats['cross_split_sessions']}; duplicate source rows: {newstats['duplicate_source_rows']}; same-split duplicate excess retained: {newstats['same_split_duplicate_excess']}.",
        'Held-out leakage compares BOTH native inference and actual training-prefix hashes against BOTH representations of eligible original train rows. Training manifests contain train rows only; evaluation manifests contain held-out rows only. Compatible counts remain reported independently by original split.',
        'Detailed by-model recovery/new-rejection cross-tabs: v22_v23_transitions.json. Full row decisions: compatibility_audit.jsonl. Unique transition audit: record_transitions.jsonl. Adaptation counts and clean evaluation counts: stats.json.',
        'No target weights, target forward passes, target caches, token-budget profiling or formal training were run. No original dataset, converter, official template, or v2.2 result was modified. No commit or push.',
        'Remaining limitations: ambiguous historical text/tool causality, references/compositions, unknown extensions, literal markers, later/mixed-priority instructions, historical reasoning native omission, and strict continuation failures remain rejected. Local unconstrained target sampling is not a claim that Portal/provider constrained decoding or runtime schema validation is reproduced.',
        'Full interface and reproduction commands: [parser_interface.md](parser_interface.md). Regression and real-record evidence: [regression_test_results.log](regression_test_results.log), [real_record_regressions.json](real_record_regressions.json).']
    with (a.current/'v23_comparison_report.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    db.close();print(json.dumps(dict(transitions=counts,tokens=token_changes)))


if __name__=='__main__':main()
