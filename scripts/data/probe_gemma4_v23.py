"""Native differential probes and a frozen-v2.2 token/ownership regression sample.

No rendered private text, schema values, or argument/property names are emitted.
"""
import argparse
import collections
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from deepspec.data.gemma4_protocol import render_record, CompatibilityError


def nodes(tools):
    def walk(n,path):
        if not isinstance(n,dict):return
        yield n,path
        for sub in (n.get('properties') or {}).values():yield from walk(sub,path+'.properties.*')
        if 'items' in n:yield from walk(n['items'],path+'.items')
        for k in ('$defs','definitions'):
            for sub in (n.get(k) or {}).values():yield from walk(sub,path+'.'+k+'.*')
        for k in ('anyOf','oneOf','allOf'):
            for sub in n.get(k,[]):yield from walk(sub,path+'.'+k+'[]')
    for t in tools:
        yield t,'tools[]'
        f=t.get('function',{});yield f,'tools[].function'
        if f.get('parameters'):yield from walk(f['parameters'],'tools[].function.parameters')


def main():
    p=argparse.ArgumentParser();p.add_argument('--candidate',type=Path,required=True);p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--diagnosis',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--model',required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    stats=json.loads((a.previous/'stats.json').read_text())
    assert hashlib.sha256(a.baseline.read_bytes()).hexdigest()==stats['parser_sha256']
    spec=importlib.util.spec_from_file_location('frozen_gemma_v22',a.baseline);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    diagnosis=json.loads(a.diagnosis.read_text());wanted={k for k in diagnosis['fields'] if ' / <' not in k};probes={}
    selected={}; quotas=collections.Counter()
    with (a.previous/'compatibility_audit.jsonl').open() as f:
        for line in f:
            r=json.loads(line);kind='tool' if r['tool_related'] else 'ordinary'
            if r['training_compatible'] and quotas[kind]<100:
                selected[r['source_row']]=kind;quotas[kind]+=1
    comparisons=collections.Counter();transitions=[]
    for split in ('train','validation','test'):
        with (a.candidate/(split+'.jsonl')).open() as f:
            for line in f:
                r=json.loads(line)
                for node,path in nodes(r['tools']):
                    for key in node:
                        label=path+' / '+key
                        if label not in wanted or label in probes:continue
                        memo={};modified=copy.deepcopy(r['tools'],memo);del memo[id(node)][key]
                        try:
                            original=t.apply_chat_template([dict(role='user',content='probe')],tools=r['tools'],tokenize=False)
                            removed=t.apply_chat_template([dict(role='user',content='probe')],tools=modified,tokenize=False)
                            probes[label]=dict(native_text_unchanged=original==removed,native_ids_unchanged=t(original,add_special_tokens=False)['input_ids']==t(removed,add_special_tokens=False)['input_ids'])
                        except Exception as exc:probes[label]=dict(probe_exception=type(exc).__name__)
                if r['source_row'] not in selected:continue
                kind=selected[r['source_row']];before=old.render_record(r,t)
                try:after=render_record(r,t)
                except CompatibilityError as exc:
                    transitions.append(dict(source_row=r['source_row'],sample_group=kind,new_rejection=str(exc)));comparisons[kind+'_new_rejection']+=1;continue
                owned_before=[i for i,m in zip(before['input_ids'],before['loss_mask']) if m]
                owned_after=[i for i,m in zip(after['input_ids'],after['loss_mask']) if m]
                assert owned_before==owned_after, 'Unintended supervised-token change'
                comparisons[kind+'_owned_tokens_equal']+=1
                if before['input_ids']==after['input_ids']:
                    assert before['loss_mask']==after['loss_mask']
                    comparisons[kind+'_ids_and_masks_equal']+=1
                else:
                    assert 'thinking:native_default_false' in after['adaptation_flags']
                    comparisons[kind+'_documented_thinking_prefix_change']+=1
    assert quotas=={'ordinary':100,'tool':100}
    result=dict(sample_counts=dict(quotas),comparisons=dict(comparisons),sample_new_rejections=transitions,
                baseline_sha256=stats['parser_sha256'],native_field_probes=probes)
    with (a.output_dir/'native_probes_and_v22_regressions.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(comparisons=comparisons,native_probe_count=len(probes),probe_errors=sum('probe_exception' in x for x in probes.values()))))


if __name__=='__main__':main()
