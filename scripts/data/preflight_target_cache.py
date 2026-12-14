"""NOT RUN during planning: instrument the existing cache writer for preflight."""
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

def worker(rank):
    import torch
    from scripts.data import prepare_target_cache as prepare
    original=prepare.run_target_forward_with_hooks
    calls=0
    def measured(**kwargs):
        nonlocal calls
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        result=original(**kwargs)
        torch.cuda.synchronize();elapsed=time.perf_counter()-started
        tokens=int(kwargs['attention_mask'].sum())
        print(json.dumps(dict(kind='target_resource_preflight',rank=rank,call=calls,
            padded_shape=list(kwargs['input_ids'].shape),tokens=tokens,seconds=elapsed,
            tokens_per_second=tokens/elapsed,peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved())),flush=True)
        calls+=1
        return result
    prepare.run_target_forward_with_hooks=measured
    prepare.main(rank)

if __name__=='__main__':
    import torch
    torch.multiprocessing.spawn(worker,nprocs=torch.cuda.device_count())
