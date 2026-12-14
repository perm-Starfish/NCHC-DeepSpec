"""Equivalence against a frozen original metrics reference, including CUDA TTT loss."""
import ast
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from deepspec.modeling.eagle3 import loss as module

BASELINE = (Path(__file__).parent/'fixtures/eagle3_metrics_baseline.py').read_text()
node=next(n for n in ast.parse(BASELINE).body if isinstance(n,ast.FunctionDef) and n.name=='_log_eagle3_step_metrics')
assert 'draft_probs = torch.softmax' in ast.get_source_segment(BASELINE,node)


class MetricsEquivalence(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.original_metric=module.add_metric
        self.original_step=module._log_eagle3_step_metrics
        self.captured={}
        def capture(name,value,**kwargs):
            self.captured[name]=(value.detach().clone(),{k:v.detach().clone() if torch.is_tensor(v) else v for k,v in kwargs.items()})
        self.capture=capture
        ns={'torch':torch,'add_metric':capture}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'<frozen-original>','exec'),ns)
        self.baseline=ns['_log_eagle3_step_metrics']
        module.add_metric=capture

    def tearDown(self):
        module.add_metric=self.original_metric
        module._log_eagle3_step_metrics=self.original_step

    def compare(self,device,dtype,shape,noncontiguous=False):
        b,t,v=shape
        x=torch.randn(b,t,v,device=device,dtype=dtype,requires_grad=True)
        if noncontiguous:x=x.transpose(0,1).contiguous().transpose(0,1)
        y=torch.softmax(torch.randn(b,t,v,device=device),-1)
        before=x.detach().clone()
        for kind in ('none','mixed','all'):
            mask=torch.zeros(b,t,1,device=device) if kind=='none' else torch.ones(b,t,1,device=device)
            if kind=='mixed':mask[:,::3]=0
            kwargs=dict(step_idx=2,draft_logits=x,target_probs=y,position_mask=mask)
            a=self.baseline(**kwargs);logged=copy.deepcopy(self.captured)
            z=self.original_step(**kwargs)
            for old,new in zip(a,z):
                torch.testing.assert_close(old,new,rtol=1e-6,atol=2e-7)
                self.assertFalse(new.requires_grad)
            for key,(value,kw) in logged.items():
                torch.testing.assert_close(value,self.captured[key][0],rtol=1e-6,atol=2e-6)
                self.assertEqual(kw.keys(),self.captured[key][1].keys())
                for k in kw:
                    if torch.is_tensor(kw[k]):torch.testing.assert_close(kw[k],self.captured[key][1][k],rtol=0,atol=0)
                    else:self.assertEqual(kw[k],self.captured[key][1][k])
            torch.testing.assert_close(before,x.detach(),rtol=0,atol=0)
        print(json.dumps({'device':device,'dtype':str(dtype),'shape':shape,'noncontiguous':noncontiguous,'passed':True}),flush=True)

    def test_cpu(self):
        torch.set_num_threads(1)
        for dtype in (torch.float32,torch.bfloat16):
            self.compare('cpu',dtype,(2,259,4099),True)
            self.compare('cpu',dtype,(1,1,17))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_cuda_native_vocab(self):
        for dtype in (torch.float32,torch.bfloat16):
            self.compare('cuda',dtype,(1,129,262144))
        self.compare('cuda',torch.bfloat16,(2,257,8193),True)

    def test_extremes_and_ties(self):
        x=torch.tensor([[[10000.,-10000.,0.],[0.,0.,0.]]],requires_grad=True)
        y=torch.tensor([[[1.,0.,0.],[1/3,1/3,1/3]]])
        kw=dict(step_idx=0,draft_logits=x,target_probs=y,position_mask=torch.ones(1,2,1))
        for a,b in zip(self.baseline(**kw),self.original_step(**kw)):torch.testing.assert_close(a,b,rtol=0,atol=0)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_actual_seven_step_loss_and_gradients(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w=torch.nn.Parameter(torch.randn(8,8,device='cuda')*.1)
                self.head=torch.nn.Parameter(torch.randn(8,257,device='cuda')*.1)
            def forward(self,hidden_states=None,target_last_hidden_states=None,target_logits_only=False,**kw):
                if target_logits_only:return target_last_hidden_states@self.head
                h=torch.tanh(hidden_states@self.w)
                return SimpleNamespace(hidden_states=h,draft_logits=h@self.head)
        a=TinyModel();b=copy.deepcopy(a)
        mask=torch.ones(2,131,device='cuda');mask[:,::4]=0
        batch=dict(input_ids=torch.zeros(2,131,dtype=torch.long,device='cuda'),loss_mask=mask,
            attention_mask=torch.ones_like(mask),target_hidden_states=torch.randn(2,131,8,device='cuda'),
            target_last_hidden_states=torch.randn(2,131,8,device='cuda'))
        results=[]
        for model,metrics in [(a,self.baseline),(b,self.original_step)]:
            module._log_eagle3_step_metrics=metrics
            loss=module.compute_eagle3_loss(model=model,batch=batch,ttt_length=7,step_loss_decay=.8)
            loss.backward()
            results.append((loss.detach(),[p.grad.detach().clone() for p in model.parameters()]))
        torch.testing.assert_close(results[0][0],results[1][0],rtol=0,atol=0)
        for x,y in zip(results[0][1],results[1][1]):torch.testing.assert_close(x,y,rtol=0,atol=0)

if __name__=='__main__':unittest.main(verbosity=2)
