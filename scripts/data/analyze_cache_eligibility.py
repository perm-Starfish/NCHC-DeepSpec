"""CPU-only threshold comparison and targeted real-mask anchor checks."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--profile',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    assert not a.output.exists()
    rows=[json.loads(x) for x in (a.profile/'token_index.jsonl').open()]
    assert len(rows)==392346 and all(r['split']=='train' for r in rows)
    rows=[r for r in rows if r['tokens']<=32768]
    result={'max_length':32768,'thresholds':{},'mask_checks':[]}
    for threshold in (1,2,7,14):
        selected=[r for r in rows if r['loss_tokens']>=threshold]
        n=len(selected);t=sum(r['tokens'] for r in selected)
        result['thresholds'][str(threshold)]={'records':n,'tokens':t,'supervised_tokens':sum(r['loss_tokens'] for r in selected),
            'cache_tib':(t*64518+n*56)/2**40,'by_group':dict(Counter(r['original_group'] for r in selected)),
            'tool_related':sum(r['tool_related'] for r in selected),
            'exact_target_source':sum(r['source_model']=='google/gemma-4-31B-it' for r in selected)}
    # Two records per observed group/loss-band/length-bin, ordered by source row.
    buckets=defaultdict(list)
    for r in rows:
        band=next(t for t in (1,6,13,10**9) if r['loss_tokens']<=t)
        length=next(t for t in (2048,4096,8192,16384,32768) if r['tokens']<=t)
        key=(r['original_group'],band,length)
        if len(buckets[key])<2:buckets[key].append(r)
    chosen={r['source_row']:r for b in buckets.values() for r in b}
    import torch
    torch.set_num_threads(1)
    from transformers import AutoTokenizer
    from deepspec.data.gemma4_protocol import render_record
    from scripts.data.validate_gemma4_v2 import digest
    tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    ns={'torch':torch}
    # Execute verbatim CPU-safe helpers, avoiding CUDA/Triton model imports.
    for rel,names in [('deepspec/modeling/dspark/common.py',{'build_anchor_candidate_mask','sample_anchor_positions','build_eval_mask'}),
                      ('deepspec/modeling/eagle3/loss.py',{'_shift_with_zero_padding','_build_next_token_position_mask'})]:
        tree=ast.parse((ROOT/rel).read_text())
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(ROOT/rel),'exec'),ns)
    def check(mask):
        m=torch.tensor([mask]);n=len(mask)
        valid=ns['build_anchor_candidate_mask'](seq_len=n,loss_mask=m)
        anchors,keep=ns['sample_anchor_positions'](seq_len=n,loss_mask=m,num_anchors=512,device=torch.device('cpu'))
        labels=anchors.unsqueeze(-1)+torch.arange(1,8).view(1,1,-1)
        em=ns['build_eval_mask'](seq_len=n,loss_mask=m,label_indices=labels,safe_label_indices=labels.clamp(max=n-1),block_keep_mask=keep)
        pos=ns['_build_next_token_position_mask'](loss_mask=m,attention_mask=torch.ones_like(m)).squeeze(-1)
        pos=ns['_shift_with_zero_padding'](pos,left=False)
        steps=[]
        for _ in range(7):
            steps.append(int(pos.sum()));pos=ns['_shift_with_zero_padding'](pos,left=False)
        longest=run=0
        for x in mask:
            run=run+1 if x else 0;longest=max(run,longest)
        assert int(keep.sum())==min(512,int(valid.sum()))
        assert bool(em.any())==bool(valid.any())
        return dict(loss_tokens=sum(mask),longest_supervised_run=longest,valid_dspark_anchors=int(valid.sum()),
                    sampled_dspark_targets=int(em.sum()),sampled_full_7_target_blocks=int(em.all(-1).sum()),eagle3_step_valid_tokens=steps)
    result['synthetic']={name:check(mask) for name,mask in {
        'one_token':[0]*10+[1]+[0]*3,'two_adjacent':[0]*10+[1,1]+[0]*3,
        'fourteen_isolated':[0,1]*14+[0],'eight_contiguous':[0]*10+[1]*8+[0]*3}.items()}
    with (a.candidate/'train.jsonl').open() as f:
        for raw in f:
            r=json.loads(raw);meta=chosen.get(r.get('source_row'))
            if meta is None:continue
            x=render_record(r,tokenizer)
            assert len(x['input_ids'])==meta['tokens'] and sum(x['loss_mask'])==meta['loss_tokens'] and digest(x['input_ids'])==meta['full_hash']
            result['mask_checks'].append(dict(source_row=r['source_row'],original_group=meta['original_group'],tokens=meta['tokens'],**check(x['loss_mask'])))
    assert len(result['mask_checks'])==len(chosen)
    result['sample_count']=len(chosen)
    result['sample_only_not_population_certification']=True
    result['source_hashes']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'deepspec/modeling/dspark/common.py',ROOT/'deepspec/modeling/eagle3/loss.py',ROOT/'deepspec/data/gemma4_protocol.py',a.profile/'token_index.jsonl']}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'thresholds':result['thresholds'],'sample_count':len(chosen),'synthetic':result['synthetic']},indent=2))

if __name__=='__main__':main()
