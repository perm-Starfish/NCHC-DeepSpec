"""Future GPU resource check only: actual trainer forward/backward, no train loop.

This script is intentionally NOT run during CPU planning. Uses disposable in-memory
optimizer updates to include optimizer allocation; never saves weights or runs eval.
"""
import argparse
import json
import os
from pathlib import Path
import time
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def worker_impl(rank,args):
    import torch
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from deepspec.utils import load_config,parse_opts_to_config,seed_all
    cfg=parse_opts_to_config(args.opts,load_config(args.config))
    seed_all(int(cfg.seed))
    cfg.data.target_cache_path=args.cache
    cfg.train.local_batch_size=1
    cfg.train.global_batch_size=torch.cuda.device_count()
    cfg.train.max_train_steps=20
    cfg.train.warmup_ratio=0
    cfg.logging.checkpoint_dir=str(Path(args.output)/'unused-checkpoints')
    cfg.logging.tensorboard_dir=str(Path(args.output)/'metrics')
    trainer=cfg.train.trainer_cls(rank,cfg)
    dataset=trainer.train_dataset
    lengths=[dataset._read_record(i)['seq_len'] for i in range(len(dataset))]
    # Same worst-case shape on every rank avoids collective divergence.
    targets=[4096,8192,16384]
    signals=list(map(json.loads,(Path(args.selection)/'signal_audit.jsonl').open()))
    assert len(signals)==len(dataset)
    short=[i for i,s in enumerate(signals) if 2<=s['loss_tokens']<=6 and lengths[i]<=args.max_length]
    indices=[min(short,key=lambda i:lengths[i])] if short else []
    for t in targets:
        available=[i for i,n in enumerate(lengths) if n<=min(t,args.max_length)]
        if available:
            i=max(available,key=lambda i:lengths[i])
            if i not in indices:indices.append(i)
    if args.only_length:
        indices=[max((i for i,n in enumerate(lengths) if n<=args.only_length),key=lambda i:lengths[i])]
    out=[]
    trainer.model.train()
    for i in indices:
        for repeat in range(3):
            Path(args.output,f'active-{rank}.json').write_text(json.dumps(dict(index=i,tokens=lengths[i],repeat=repeat,started_unix=time.time())))
            dist.barrier();torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            batch=trainer.data_collator_cls()([dataset[i]])
            batch={k:v.to(trainer.device) for k,v in batch.items()}
            batch['input_ids']=batch['input_ids'].long()
            # Conservatively model the trainer's CUDAPrefetcher next-batch residency.
            next_batch_residency={k:v.clone() for k,v in batch.items()}
            load_seconds=time.perf_counter()-start
            torch.cuda.synchronize();forward_start=time.perf_counter()
            loss=trainer.run_batch(batch)
            torch.cuda.synchronize();forward_seconds=time.perf_counter()-forward_start
            assert torch.isfinite(loss) and loss.item()>0
            # Preserve a completed forward even if the subsequent backward OOMs.
            with Path(args.output,f'forward-{rank}.jsonl').open('a') as handle:
                handle.write(json.dumps(dict(index=i,tokens=lengths[i],repeat=repeat,
                    loss=float(loss.detach()),forward_seconds=forward_seconds,
                    peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved()))+'\n')
            backward_start=time.perf_counter()
            loss.backward()
            torch.cuda.synchronize();backward_seconds=time.perf_counter()-backward_start
            norm=FSDP.clip_grad_norm_(trainer.model,1.)
            assert torch.isfinite(norm) and norm.item()>0
            trainer.optimizer.step()
            torch.cuda.synchronize()
            out.append(dict(rank=rank,index=i,tokens=lengths[i],repeat=repeat,loss=float(loss.detach()),
                grad_norm=float(norm),seconds=time.perf_counter()-start,load_seconds=load_seconds,
                forward_seconds=forward_seconds,backward_seconds=backward_seconds,
                supervised_tokens=signals[i]['loss_tokens'],valid_anchors=signals[i]['anchors'],
                eagle_valid_tokens=signals[i]['eagle_counts'],
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
            Path(args.output,f'rank-{rank}.json').write_text(json.dumps(out,indent=2)+'\n')
            print(json.dumps(out[-1]),flush=True)
            del loss,batch,next_batch_residency
    Path(args.output,f'rank-{rank}.json').write_text(json.dumps(out,indent=2)+'\n')
    dataset.close();trainer.clean_up()

def worker(rank,args):
    try:
        worker_impl(rank,args)
    except Exception as exc:
        import torch
        active_path=Path(args.output,f'active-{rank}.json')
        active=json.loads(active_path.read_text()) if active_path.exists() else {}
        Path(args.output,f'error-{rank}.json').write_text(json.dumps(dict(
            exception=type(exc).__name__,message=str(exc),
            active=active,attempt_seconds=time.time()-active['started_unix'] if 'started_unix' in active else None,
            peak_allocated=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else None,
            peak_reserved=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else None),indent=2))
        raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--cache',required=True)
    p.add_argument('--selection',required=True)
    p.add_argument('--output',required=True);p.add_argument('--max-length',type=int,default=8192)
    p.add_argument('--only-length',type=int,default=0,help='Run one boundary after an earlier length failed')
    p.add_argument('--opts',action='append',default=[])
    a=p.parse_args();Path(a.output).mkdir(parents=True,exist_ok=False)
    import torch
    assert torch.cuda.device_count()>0
    torch.set_float32_matmul_precision('high')
    torch.multiprocessing.spawn(worker,args=(a,),nprocs=torch.cuda.device_count())

if __name__=='__main__':main()
