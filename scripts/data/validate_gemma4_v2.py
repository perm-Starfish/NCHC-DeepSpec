#!/usr/bin/env python3
"""Streaming structural validation; never loads model weights or truncates."""
import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from deepspec.data.gemma4_protocol import PARSER_VERSION, CompatibilityError, render_record


def init(model):
    global tokenizer
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)


def digest(ids):
    import struct
    return hashlib.sha256(struct.pack('<' + 'I' * len(ids), *ids)).hexdigest()


def process(item):
    split, line, raw, context = item
    r = json.loads(raw)
    out = {k: r.get(k) for k in ('source_row', 'group', 'original_group', 'source_model', 'generation_mode', 'session_key')}
    out.update(split=split, line=line, conditional_flags=r.get('validation_flags', []),
               normalization_flags=r.get('normalization_flags', []), requires_validation=r.get('requires_validation'),
               training_compatible=False, evaluation_compatible=False, rejection_reasons=[], evaluation_reasons=[],
               adaptation_flags=[], strict_prefix_reason=None, invariants={}, full_hash=None, prompt_hash=None, training_prompt_hash=None,
               tool_related=bool(r.get('tools') or any(m.get('tool_calls') or m.get('role') == 'tool' for m in r['conversations'])))
    try:
        x = render_record(r, tokenizer)
        out.update(invariants=x['invariants'], adaptation_flags=x['adaptation_flags'], strict_prefix_reason=x['strict_prefix_reason'], tokens=len(x['input_ids']), loss_tokens=sum(x['loss_mask']),
                   full_hash=digest(x['input_ids']), over_context_limit=len(x['input_ids']) > context,
                   training_prompt_hash=digest([t for t, (_, b) in zip(x['input_ids'], x['offsets']) if b <= x['generation_start']]))
        out['training_compatible'] = True
        if x['evaluation_reason']:
            out['evaluation_reasons'].append(x['evaluation_reason'])
        else:
            out['evaluation_compatible'] = True
            out['prompt_hash'] = digest(x['prompt_ids'])
    except CompatibilityError as exc:
        out['rejection_reasons'].append(str(exc))
    except Exception as exc:
        out['rejection_reasons'].append('unexpected_' + type(exc).__name__)
    return out


def rows(root, context, limit):
    for split in ('train', 'validation', 'test'):
        with (root / (split + '.jsonl')).open() as f:
            for line, raw in enumerate(f, 1):
                if limit and line > limit: break
                yield split, line, raw, context


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit-per-split', type=int, default=0)
    a = p.parse_args()
    if a.workers < 1 or a.limit_per_split < 0: p.error('invalid limits')
    os.umask(0o077)
    a.output_dir.mkdir(parents=True, exist_ok=False)
    config = json.loads((a.model / 'config.json').read_text())
    context = config.get('text_config', config)['max_position_embeddings']
    provenance = dict(parser_version=PARSER_VERSION, git_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        started_utc=datetime.now(timezone.utc).isoformat(), transformers_version=version('transformers'), tokenizers_version=version('tokenizers'),
        parser_sha256=file_hash(Path(__file__).resolve().parents[2] / 'deepspec/data/gemma4_protocol.py'),
        tool_policy_sha256=file_hash(Path(__file__).resolve().parents[2] / 'deepspec/data/gemma4_tools.py'),
        validator_sha256=file_hash(Path(__file__)), dataset_version='2.0', context_limit=context,
        model=str(a.model), command=sys.argv, policy='all exact cross-split members quarantined; same-split retained; eval/train prompt overlap excluded only from clean eval',
        hashes={str(f):file_hash(f) for f in [a.model/'chat_template.jinja', a.model/'tokenizer.json', a.model/'tokenizer_config.json', a.input_dir/'dataset_schema.md', a.input_dir/'SHA256SUMS']})
    (a.output_dir/'stats.json').write_text(json.dumps(dict(status='incomplete', **provenance), indent=2))
    integrity = {}
    for line in (a.input_dir/'SHA256SUMS').read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        name = name.lstrip('*')
        path = a.input_dir/name
        if path.resolve().parent != a.input_dir.resolve():
            raise ValueError('Unsafe checksum filename')
        integrity[name] = file_hash(path) == expected
    if not all(integrity.values()): raise ValueError('Dataset checksum mismatch')
    provenance['input_checksum_results'] = integrity
    db = sqlite3.connect(a.output_dir/'audit.sqlite3')
    db.execute('create table audit (n integer primary key, row integer, split text, session text, full text, prompt text, trainprompt text, compatible integer, payload text)')
    excluded = set()
    with (a.input_dir/'excluded.jsonl').open() as f:
        for line in f: excluded.add(json.loads(line)['row'])
    with mp.get_context('spawn').Pool(a.workers, initializer=init, initargs=(str(a.model),)) as pool:
        for n, r in enumerate(pool.imap(process, rows(a.input_dir, context, a.limit_per_split), chunksize=8), 1):
            if r['source_row'] in excluded:
                r['rejection_reasons'].append('cpu_quarantined_record_present')
                r['training_compatible'] = r['evaluation_compatible'] = False
            db.execute('insert into audit values (?,?,?,?,?,?,?,?,?)', (n,r['source_row'],r['split'],r['session_key'],r['full_hash'],r['prompt_hash'],r['training_prompt_hash'],int(r['training_compatible']),json.dumps(r)))
            if n % 5000 == 0:
                db.commit(); print(json.dumps({'scanned':n}), flush=True)
    db.commit()
    for col in ('row','session','full','prompt','trainprompt'):
        db.execute(f'create index ix_{col} on audit ({col})')
    db.execute('create table cross_full as select full from audit where full is not null group by full having count(distinct split)>1')
    db.execute('create unique index cross_full_ix on cross_full(full)')
    db.execute('create table repeated_rows as select row from audit group by row having count(*)>1')
    db.execute('create table cross_sessions as select session from audit where session is not null and session != "" group by session having count(distinct split)>1')
    db.execute('create table train_sources as select trainprompt,prompt from audit where split="train" and compatible=1 and full not in (select full from cross_full) and row not in (select row from repeated_rows)')
    db.execute('create table train_prompts as select trainprompt from train_sources where trainprompt is not null union select prompt from train_sources where prompt is not null')
    db.execute('create unique index train_prompt_ix on train_prompts(trainprompt)')
    stats = dict(status='pilot' if a.limit_per_split else 'complete', **provenance)
    counts=collections.Counter(); by_split=collections.defaultdict(collections.Counter); reasons=collections.Counter()
    adaptations=collections.Counter(); prefix_reasons=collections.Counter()
    flags=collections.defaultdict(collections.Counter); groups=collections.defaultdict(collections.Counter); models=collections.defaultdict(collections.Counter)
    handles={name:(a.output_dir/(name+'.jsonl')).open('w') for name in ('compatibility_audit','rejected','training_eligible','evaluation_eligible','duplicate_conflicts')}
    def emit(name, r): handles[name].write(json.dumps(r, ensure_ascii=False)+'\n')
    query='''select payload, full in (select full from cross_full), row in (select row from repeated_rows),
        (prompt in (select trainprompt from train_prompts) or trainprompt in (select trainprompt from train_prompts)), session in (select session from cross_sessions) from audit order by n'''
    for payload, cross, repeat, overlap, session_overlap in db.execute(query):
        r=json.loads(payload)
        if cross: r['rejection_reasons'].append('exact_cross_split_token_duplicate')
        if repeat: r['rejection_reasons'].append('duplicate_source_row')
        if cross or repeat: r['training_compatible']=r['evaluation_compatible']=False
        r['training_eligible']=r['split']=='train' and r['training_compatible'] and not r.get('over_context_limit',False)
        r['evaluation_eligible']=r['split']!='train' and r['evaluation_compatible'] and not r.get('over_context_limit',False)
        r['prompt_overlap_with_train']=bool(overlap)
        r['session_overlap']=bool(session_overlap)
        if r['split'] != 'train' and (overlap or session_overlap):
            r['evaluation_eligible']=False
            r['evaluation_reasons'].append('train_prompt_overlap' if overlap else 'cross_split_session_overlap')
        outcome={k:int(r.get(k,False)) for k in ('training_compatible','evaluation_compatible','training_eligible','evaluation_eligible','over_context_limit','prompt_overlap_with_train')}
        outcome['records']=1
        counts.update(outcome); by_split[r['split']].update(outcome)
        groups[r['original_group']].update(outcome); models[r['source_model']].update(outcome)
        if r['tool_related']: groups['ALL_TOOL_RELATED'].update(outcome)
        for flag in r['conditional_flags']: flags[flag].update(outcome)
        reasons.update(r['rejection_reasons'] + r['evaluation_reasons'])
        adaptations.update(r['adaptation_flags'])
        if r['strict_prefix_reason']: prefix_reasons[r['strict_prefix_reason']]+=1
        emit('compatibility_audit',r)
        manifest={k:r[k] for k in ('source_row','split','line','full_hash','prompt_hash')}
        if r['training_eligible']: emit('training_eligible',manifest)
        if r['evaluation_eligible']: emit('evaluation_eligible',manifest)
        if not r['training_compatible'] or not r['evaluation_compatible']: emit('rejected',r)
        if cross: emit('duplicate_conflicts',manifest)
    for f in handles.values(): f.close()
    stats.update(adaptation_flags=dict(adaptations),strict_prefix_reasons=dict(prefix_reasons),counts=dict(counts),by_split=dict(by_split),reasons=dict(reasons),conditional_flags=dict(flags),by_group=dict(groups),by_model=dict(models),
        completed_utc=datetime.now(timezone.utc).isoformat(),
        duplicate_source_rows=db.execute('select count(*) from repeated_rows').fetchone()[0],
        cross_split_sequence_groups=db.execute('select count(*) from cross_full').fetchone()[0],
        cross_split_sessions=db.execute('select count(*) from cross_sessions').fetchone()[0],
        same_split_duplicate_excess=db.execute('select coalesce(sum(c-1),0) from (select count(*) c from audit where full is not null group by split,full)').fetchone()[0],
        unrenderable_duplicate_check_unavailable=counts['records']-db.execute('select count(*) from audit where full is not null').fetchone()[0])
    if not a.limit_per_split and counts['records'] != 409178: stats['status']='count_mismatch'
    (a.output_dir/'stats.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False))
    db.commit(); db.close()
    print(json.dumps({'status':stats['status'],'counts':counts,'by_split':by_split,'reasons':reasons}),flush=True)


if __name__ == '__main__': main()
