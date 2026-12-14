"""Explicit future selection: complete original train records with valid anchors.

Not executed during planning. Writes metadata manifests only, never conversations.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import multiprocessing as mp
from collections import Counter
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

def init_worker(model):
    global tokenizer
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(1)
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)

def check_signal(item):
    row,meta=item
    from deepspec.data.gemma4_protocol import render_record
    from scripts.data.validate_gemma4_v2 import digest
    out=render_record(row,tokenizer);m=out['loss_mask']
    assert len(m)==meta['tokens'] and sum(m)==meta['loss_tokens']
    assert digest(out['input_ids'])==meta['full_hash']
    anchors=sum(bool(x and y) for x,y in zip(m,m[1:]))
    eagle_counts=[sum(m[2+step:]) for step in range(7)]
    return dict(source_row=row['source_row'],tokens=len(m),loss_tokens=sum(m),anchors=anchors,eagle_counts=eagle_counts,
                original_group=meta['original_group'],source_model=meta['source_model'],tool_related=meta['tool_related'])

def input_rows(path,wanted):
    with path.open() as f:
        for row in map(json.loads,f):
            if row['source_row'] in wanted:yield row,wanted[row['source_row']]

def finalize_assessment(a,candidates,upstream):
    from deepspec.data.gemma4_provenance import file_digest
    root=a.finalize_from_assessment
    info=json.loads((root/'selection.json').read_text())
    assert info['kind']=='eligibility-assessment' and info['assessment_max_length']>=a.max_length
    assert info['parent_stats_sha256']==file_digest(a.validation/'stats.json')
    assert info['input_train_sha256']==file_digest(a.candidate/'train.jsonl')
    assert info['signal_audit_sha256']==file_digest(root/'signal_audit.jsonl')
    wanted={r['source_row']:r for r in candidates}
    signals=[s for s in map(json.loads,(root/'signal_audit.jsonl').open()) if s['tokens']<=a.max_length]
    rejected=[s for s in map(json.loads,(root/'signal_rejected.jsonl').open()) if s['tokens']<=a.max_length]
    assert {s['source_row'] for s in signals+rejected}==set(wanted)
    assert len(signals+rejected)==len(wanted)
    for s in signals:
        assert s['anchors']>0 and all(s['eagle_counts'])
        assert all(s[k]==wanted[s['source_row']][k] for k in ('tokens','loss_tokens','original_group','source_model','tool_related'))
    rows=[upstream[s['source_row']] for s in signals]
    a.output_dir.mkdir(parents=True,mode=0o700)
    shutil.copyfile(a.validation/'stats.json',a.output_dir/'stats.json')
    for name,data in [('training_eligible.jsonl',rows),('signal_audit.jsonl',signals),('signal_rejected.jsonl',rejected)]:
        with (a.output_dir/name).open('w') as f:
            for r in data:f.write(json.dumps(r)+'\n')
    nt=sum(s['tokens'] for s in signals)
    final=dict(info,kind='reviewed-selection',max_length=a.max_length,records=len(rows),candidates=len(wanted),rejected=len(rejected),
        tokens=nt,supervised_tokens=sum(s['loss_tokens'] for s in signals),cache_tib=(nt*64518+len(rows)*56)/2**40,
        manifest_sha256=file_digest(a.output_dir/'training_eligible.jsonl'),signal_audit_sha256=file_digest(a.output_dir/'signal_audit.jsonl'),
        assessment_source=str(root),assessment_summary_sha256=file_digest(root/'selection.json'),
        selector_sha256=file_digest(Path(__file__)))
    (a.output_dir/'selection.json').write_text(json.dumps(final,indent=2)+'\n')
    print(json.dumps({k:v for k,v in final.items() if k!='by_length'},indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',type=Path,required=True)
    p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--max-length',type=int,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--preflight',action='store_true',help='Small diagnostic manifest, not final selection')
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--assessment-max-length',type=int,default=0,help='Optionally assess larger lengths without adding them to the final manifest')
    p.add_argument('--assessment-only',action='store_true',help='Assess signals; do not create a training selection manifest')
    p.add_argument('--finalize-from-assessment',type=Path,default=None)
    a=p.parse_args()
    assert not a.output_dir.exists()
    from deepspec.data.gemma4_provenance import file_digest
    from deepspec.data.gemma4_protocol import render_record
    from scripts.data.validate_gemma4_v2 import digest
    ps=json.loads((a.profile/'stats.json').read_text())
    for path,h in ps['identities'].items():
        assert file_digest(path)==h, f'Changed provenance: {path}'
    # Profile token index is independently joined to authoritative manifests below.
    upstream={r['source_row']:r for r in map(json.loads,(a.validation/'training_eligible.jsonl').open())}
    audited={}
    for r in map(json.loads,(a.validation/'compatibility_audit.jsonl').open()):
        if r['training_eligible']:
            assert r['split']=='train' and upstream[r['source_row']]['full_hash']==r['full_hash']
            audited[r['source_row']]=r
    candidates=[]
    for r in map(json.loads,(a.profile/'token_index.jsonl').open()):
        assert all(v==audited[r['source_row']][k] for k,v in r.items())
        if r['tokens']<=max(a.max_length,a.assessment_max_length) and r['loss_tokens']>=2:candidates.append(r)
    if a.finalize_from_assessment:
        assert not a.assessment_only and not a.preflight and not a.assessment_max_length
        finalize_assessment(a,candidates,upstream)
        return
    if a.preflight:
        short_candidates=sorted((r for r in candidates if 2<=r['loss_tokens']<=6),key=lambda r:(r['tokens'],r['source_row']))[:4]
        buckets={}
        for r in candidates:
            bucket=(r['original_group'],next(c for c in (512,2048,4096,8192,16384,32768,262144) if r['tokens']<=c))
            buckets.setdefault(bucket,[]).append(r)
        candidates=[r for b in buckets.values() for r in sorted(b,key=lambda x:(-x['tokens'],x['source_row']))[:2]]
        candidates=list({r['source_row']:r for r in candidates+short_candidates}.values())
    wanted={r['source_row']:r for r in candidates}
    accepted=[];rejected=[];seen=set();tokens=loss=0;signal=[]
    assert a.workers>=1
    with mp.get_context('spawn').Pool(a.workers,initializer=init_worker,initargs=(a.model,)) as pool:
        for s in pool.imap(check_signal,input_rows(a.candidate/'train.jsonl',wanted),chunksize=8):
            key=s['source_row'];assert key not in seen;seen.add(key)
            if not s['anchors'] or not all(s['eagle_counts']):
                rejected.append(dict(s,reason='no_common_training_signal'))
                continue
            signal.append(s)
            if s['tokens']<=a.max_length:
                accepted.append(upstream[key]);tokens+=s['tokens'];loss+=s['loss_tokens']
            if len(seen)%10000==0:print(json.dumps({'checked':len(seen),'accepted':len(accepted)}),flush=True)
    assert seen==set(wanted) and accepted
    a.output_dir.mkdir(parents=True,mode=0o700)
    # Guard currently requires sibling stats.json. Keep it byte-identical and clearly
    # identify it as parent validation, not fabricated subset-validation statistics.
    shutil.copyfile(a.validation/'stats.json',a.output_dir/'stats.json')
    outputs=[('signal_rejected.jsonl',rejected),('signal_audit.jsonl',signal)]
    if not a.assessment_only:outputs.insert(0,('training_eligible.jsonl',accepted))
    for name,rows in outputs:
        with (a.output_dir/name).open('w') as f:
            for r in rows:f.write(json.dumps(r)+'\n')
    summary=dict(kind='eligibility-assessment' if a.assessment_only else ('preflight' if a.preflight else 'reviewed-selection'),parent_validation=str(a.validation),
        parent_stats_sha256=file_digest(a.validation/'stats.json'),input_train_sha256=file_digest(a.candidate/'train.jsonl'),
        manifest_sha256=None if a.assessment_only else file_digest(a.output_dir/'training_eligible.jsonl'),max_length=a.max_length,min_loss_tokens=2,
        anchor_rule='adjacent supervised pair; all seven Eagle3 shifted masks nonempty',
        candidates=len(wanted),records=len(accepted),rejected=len(rejected),tokens=tokens,supervised_tokens=loss,
        cache_tib=(tokens*64518+len(accepted)*56)/2**40)
    summary['assessment_max_length']=max(a.max_length,a.assessment_max_length)
    summary['signal_audit_sha256']=file_digest(a.output_dir/'signal_audit.jsonl')
    summary['selector_sha256']=file_digest(Path(__file__))
    summary['by_length']={}
    for cap in (4096,8192,16384):
        if cap>summary['assessment_max_length']:continue
        subset=[s for s in signal if s['tokens']<=cap];nt=sum(s['tokens'] for s in subset)
        summary['by_length'][str(cap)]=dict(records=len(subset),tokens=nt,supervised_tokens=sum(s['loss_tokens'] for s in subset),
            valid_anchors=sum(s['anchors'] for s in subset),min_anchors=min((s['anchors'] for s in subset),default=0),
            cache_tib=(nt*64518+len(subset)*56)/2**40,by_group=dict(Counter(s['original_group'] for s in subset)),
            by_source_model=dict(Counter(s['source_model'] for s in subset)),tool_related=sum(s['tool_related'] for s in subset),
            exact_target_source=sum(s['source_model']=='google/gemma-4-31B-it' for s in subset))
    (a.output_dir/'selection.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
