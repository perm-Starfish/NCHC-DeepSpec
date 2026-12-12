"""Inventory v2.2-rejected schema keys, never payload values or property names."""
import argparse
import collections
import json
from pathlib import Path


def fields(tools):
    found=set()
    def walk(n,path,root=False):
        if not isinstance(n,dict):found.add((path,'<nonobject>'));return
        allowed={'type','properties','required'} if root else {'type','description','properties','required','nullable','enum','items'}
        for k in n:
            if k not in allowed:found.add((path,k))
        if not isinstance(n.get('type'),str):found.add((path,'<missing_or_nonstring_type>'))
        for sub in (n.get('properties') or {}).values():walk(sub,path+'.properties.*')
        if 'items' in n:walk(n['items'],path+'.items')
        for k in ('$defs','definitions'):
            for sub in (n.get(k) or {}).values():walk(sub,path+'.'+k+'.*')
        for k in ('anyOf','oneOf','allOf'):
            for sub in n.get(k,[]):walk(sub,path+'.'+k+'[]')
    for tool in tools:
        for k in tool:
            if k not in ('type','function'):found.add(('tools[]',k))
        f=tool.get('function',{})
        for k in f:
            if k not in ('name','description','parameters'):found.add(('tools[].function',k))
        if f.get('parameters'):walk(f['parameters'],'tools[].function.parameters',True)
    return found


def main():
    p=argparse.ArgumentParser();p.add_argument('--candidate',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); affected={};chain=collections.Counter()
    with (a.previous/'compatibility_audit.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if set(r['rejection_reasons']) & {'unsupported_tool_schema_fields','unsupported_tool_definition'}:affected[r['source_row']]=r
            if r['original_group']=='tool_chain/single':chain.update(r['rejection_reasons']+r['evaluation_reasons'])
    table={};thinking=collections.Counter();historical=collections.Counter()
    for split in ('train','validation','test'):
        with (a.candidate/(split+'.jsonl')).open() as f:
            for line in f:
                r=json.loads(line)
                thinking[str(r.get('source_enable_thinking','absent'))]+=1
                if r['source_row'] not in affected:continue
                for path,key in fields(r['tools']):
                    entry=table.setdefault(path+' / '+key,dict(records=0,by_split=collections.Counter(),by_group=collections.Counter(),by_model=collections.Counter()))
                    entry['records']+=1
                    entry['by_split'][split]+=1;entry['by_group'][r['original_group']]+=1;entry['by_model'][r['source_model']]+=1
    cross={label:collections.Counter(r[key] for r in affected.values()) for label,key in (('by_split','split'),('by_group','original_group'),('by_model','source_model'))}
    result=dict(affected_records=len(affected),affected_cross_tabs=cross,fields=table,source_thinking_settings=thinking,tool_chain_single_v22_reasons=chain)
    with a.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({**result,'fields':{k:v['records'] for k,v in sorted(table.items(),key=lambda x:-x[1]['records'])}},indent=2))


if __name__=='__main__':main()
