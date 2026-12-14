"""Future CPU readback check of a small preflight cache, no model weights."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',required=True)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--train-jsonl',type=Path,required=True)
    p.add_argument('--model',required=True)
    a=p.parse_args()
    import torch
    from transformers import AutoTokenizer
    from deepspec.data.target_cache_dataset import CacheDataset
    from deepspec.data.gemma4_protocol import render_record
    from scripts.data.validate_gemma4_v2 import digest
    torch.set_num_threads(1)
    ds=CacheDataset(cache_dir=a.cache)
    meta=json.loads((a.selection/'selection.json').read_text())
    rows=list(map(json.loads,(a.selection/'training_eligible.jsonl').open()))
    assert len(ds)==len(rows)==meta['records']
    assert ds.manifest['target_layer_ids']==[5,17,29,41,58]
    assert ds.manifest['hidden_size']==5376
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    wanted={r['source_row']:i for i,r in enumerate(rows)};seen=set();tokens=0
    for r in map(json.loads,a.train_jsonl.open()):
        if r['source_row'] not in wanted:continue
        idx=wanted[r['source_row']];assert idx==len(seen)
        seen.add(r['source_row']);sample=ds[idx];out=render_record(r,tok)
        assert sample['input_ids'].tolist()==out['input_ids']
        assert sample['loss_mask'].tolist()==out['loss_mask']
        assert digest(out['input_ids'])==rows[idx]['full_hash']
        n=len(out['input_ids']);tokens+=n
        assert sample['target_hidden_states'].shape==(n,5*5376)
        assert sample['target_last_hidden_states'].shape==(n,5376)
        for key in ('target_hidden_states','target_last_hidden_states'):
            assert sample[key].dtype==torch.bfloat16 and torch.isfinite(sample[key]).all()
        del sample,out
    assert len(seen)==len(ds) and tokens==meta['tokens']
    payload=sum((Path(a.cache)/s['file_name']).stat().st_size for s in ds.manifest['shards'])
    assert payload==tokens*64518
    assert (Path(a.cache)/'samples.idx').stat().st_size==len(ds)*56
    ds.close();print(json.dumps({'status':'passed','records':len(seen),'tokens':tokens,'payload_bytes':payload}))

if __name__=='__main__':main()
