#!/usr/bin/env python3
"""CPU-only DeepSpec token profiling. Run from the DeepSpec repository."""
import argparse
import collections
import json
import multiprocessing as mp
import os
from pathlib import Path
import warnings

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
CAPS = (4096, 8192, 16384, 32768, 262144)
BYTES = 64517  # 6 BF16 hidden states of width 5376, int32 ID, uint8 mask
MIN_LOSS = 14


def init(model):
    global tokenizer, preprocess_record
    import torch
    from transformers import AutoTokenizer
    from deepspec.data.parser import preprocess_record
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore', message='System prompt from the sample.*')
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)


def profile(item):
    line, raw = item
    r = {'line': line}
    try:
        row = json.loads(raw)
        for k in ('id', 'group', 'original_group', 'source_model'):
            r[k] = row.get(k)
        out = preprocess_record(row, tokenizer, 'gemma4', max_length=CAPS[-1])
        ids, mask = out['input_ids'], out['loss_mask']
        if ids.ndim != 1 or ids.shape != mask.shape:
            raise ValueError('unexpected tensor dimensions')
        n = int(ids.numel())
        r.update(tokens=n, loss_tokens=int(mask.sum()), at_context_cap=n >= CAPS[-1],
                 prefix_loss={str(c): int(mask[:c].sum()) for c in CAPS})
        r['status'] = 'ok'
    except Exception as e:
        r.update(status='error', error=type(e).__name__)
    return r


def rows(path):
    with path.open(encoding='utf-8') as f:
        yield from enumerate(f, 1)


def summarize_lengths(hist):
    import math
    n = sum(hist.values())
    if not n:
        return {'count': 0}
    total = sum(k*v for k,v in hist.items())
    ranks = {str(p): max(1, math.ceil(n*p/100)) for p in (50,90,95,99)}
    result = {'count':n, 'total':total, 'mean':total/n, 'min':min(hist), 'max':max(hist)}
    acc = 0
    for k,v in sorted(hist.items()):
        acc += v
        for p,rank in ranks.items():
            if acc >= rank:
                result.setdefault('p'+p, k)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--limit', type=int, default=0, help='Optional diagnostic limit; 0 = all')
    a = p.parse_args()
    if a.workers < 1 or a.limit < 0:
        p.error('invalid workers or limit')
    os.umask(0o077)
    a.output_dir.mkdir(parents=True, exist_ok=False)
    counts = collections.Counter(); errors = collections.Counter()
    lengths = collections.Counter(); losses = collections.Counter()
    caps = {str(c):collections.Counter() for c in CAPS}
    groups = collections.defaultdict(collections.Counter)
    models = collections.defaultdict(collections.Counter)
    group_caps = collections.defaultdict(lambda: {str(c):collections.Counter() for c in CAPS})
    def update_cap(s, n, loss, c, prefix, capped):
        s['over_limit_or_unknown'] += int(n > c or capped)
        if not capped and n <= c and loss >= MIN_LOSS:
            s['whole_eligible'] += 1; s['whole_tokens'] += n; s['whole_loss_tokens'] += loss
        if prefix >= MIN_LOSS:
            s['prefix_eligible_estimate'] += 1; s['prefix_tokens_estimate'] += min(n,c); s['prefix_loss_tokens_estimate'] += prefix
    import itertools
    stream = rows(a.input)
    if a.limit: stream = itertools.islice(stream, a.limit)
    with (a.output_dir/'index.jsonl').open('w',encoding='utf-8') as f, mp.get_context('spawn').Pool(a.workers, initializer=init, initargs=(a.model,)) as pool:
        for r in pool.imap(profile, stream, chunksize=8):
            f.write(json.dumps(r, ensure_ascii=False)+'\n')
            counts['scanned'] += 1; counts[r['status']] += 1
            if r['status'] == 'error': errors[r['error']] += 1
            else:
                n, loss, capped = r['tokens'],r['loss_tokens'],r['at_context_cap']
                counts['at_context_cap'] += int(capped)
                counts['below_min_loss'] += int(loss < MIN_LOSS)
                lengths[n] += 1; losses[loss] += 1
                g = str(r.get('original_group') or r.get('group') or 'unknown')
                for s in (groups[g],models[str(r.get('source_model') or 'unknown')]):
                    s['count'] += 1; s['tokens'] += n; s['loss_tokens'] += loss
                for c in CAPS:
                    for s in (caps[str(c)],group_caps[g][str(c)]):
                        update_cap(s,n,loss,c,r['prefix_loss'][str(c)],capped)
            if counts['scanned'] % 5000 == 0:
                f.flush(); print(dict(counts),flush=True)
    def add_capacity(s):
        s = dict(s)
        for k in ('whole_tokens','prefix_tokens_estimate'):
            s[k+'_cache_tib'] = s.get(k,0)*BYTES/2**40
        return s
    def aggregate(d):
        return {k:dict(v,mean_tokens=v['tokens']/v['count'],cache_tib=v['tokens']*BYTES/2**40) for k,v in d.items()}
    result = dict(status='pilot' if a.limit else 'complete',input=str(a.input), model=a.model, counts=dict(counts),errors=dict(errors), token_lengths=summarize_lengths(lengths),loss_lengths=summarize_lengths(losses),bytes_per_token_estimate=BYTES,min_loss_tokens=MIN_LOSS,cache_tib_observed=sum(k*v for k,v in lengths.items())*BYTES/2**40, by_cap={k:add_capacity(v) for k,v in caps.items()},by_group=aggregate(groups),by_model=aggregate(models),by_group_cap={g:{k:add_capacity(v) for k,v in d.items()} for g,d in group_caps.items()})
    (a.output_dir/'stats.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('by_model','by_group_cap')},indent=2,ensure_ascii=False))

if __name__ == '__main__':
    main()
