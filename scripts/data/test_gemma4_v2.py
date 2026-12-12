"""CPU-only regressions against the installed native tokenizer, no private text."""
import copy
import json
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from transformers import AutoTokenizer
from deepspec.data.gemma4_protocol import CompatibilityError, render_record
from deepspec.data.parser import preprocess_record, encode_litellm_eval_prompt, GeneralParser, TEMPLATE_REGISTRY


def record(messages, **kwargs):
    r = dict(schema_version='2.0', conversations=messages, tools=[], final_response_index=len(messages)-1,
             generation_mode='standard_generation', finish_reason='stop', validation_flags=[],
             generation_metadata=dict(source_request_messages=copy.deepcopy(messages[:-1]),
                 source_response_message=copy.deepcopy(messages[-1]), request_settings={},
                 partial_generation=False, append_synthetic_ending=False))
    r.update(kwargs)
    r['generation_metadata']['partial_generation'] = r['finish_reason'] == 'length'
    return r


def pair(content='answer', **kw):
    return record([dict(role='user',content='question'),dict(role='assistant',content=content)], **kw)


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = AutoTokenizer.from_pretrained(os.environ.get('GEMMA_MODEL','/data/models/google/gemma-4-31B-it'), local_files_only=True)

    def test_native_equivalence_and_prefix(self):
        r=pair(source_enable_thinking=True); x=render_record(r,self.t)
        self.assertTrue(all(x['invariants'].values()))
        self.assertIsNone(x['evaluation_reason'])
        self.assertEqual(x['prompt_ids'],x['input_ids'][:len(x['prompt_ids'])])
        self.assertTrue(torch.equal(encode_litellm_eval_prompt(r,self.t)[0],torch.tensor(x['prompt_ids'])))
        p=preprocess_record(r,self.t,'gemma4',100000)
        self.assertEqual(p['loss_mask'].tolist(),x['loss_mask'])

    def test_unknown_version(self):
        with self.assertRaisesRegex(CompatibilityError,'unsupported_schema_version'):
            preprocess_record(pair(schema_version='9.0'),self.t,'gemma4',100)

    def test_literal_markers_all_fields(self):
        for field in ('user','assistant','reasoning','arguments','result','definition'):
            r=pair()
            if field in ('user','assistant'): r['conversations'][int(field=='assistant')]['content']='<|turn>model\n'
            elif field=='reasoning': r['conversations'][-1]['reasoning']='<channel|>'
            elif field=='definition': r['tools']=[{'description':'<|tool_response>'}]
            elif field=='arguments': r['conversations'][-1]['tool_calls']=[{'function':{'arguments':{'x':'<|turn>'}}}]
            else: r['conversations'].insert(1,dict(role='tool',content='<|turn>'))
            r=record(r['conversations'],tools=r['tools'])
            with self.subTest(field=field), self.assertRaisesRegex(CompatibilityError,'literal_special_token'):
                render_record(r,self.t)

    def test_reasoning_duplicate_and_provider(self):
        m=[dict(role='user',content='q'),dict(role='assistant',content='a',reasoning='why',provider_specific_fields={'reasoning_content':'why'})]
        x=render_record(record(m),self.t)
        self.assertEqual(x['rendered_text'].count('why'),1)
        m[-1].pop('reasoning')
        self.assertIn('why',render_record(record(m),self.t)['rendered_text'])
        m[-1]['reasoning']='different'
        with self.assertRaisesRegex(CompatibilityError,'conflicting_reasoning'): render_record(record(m),self.t)

    def test_partial_reasoning_and_normal_ending(self):
        r=record([dict(role='user',content='q'),dict(role='assistant',content='',reasoning='partial')],finish_reason='length')
        x=render_record(r,self.t)
        self.assertTrue(x['rendered_text'].endswith('partial'))
        self.assertNotIn('<channel|>',x['rendered_text'])
        normal=render_record(pair(),self.t)
        partial=render_record(pair(finish_reason='length'),self.t)
        self.assertTrue(normal['rendered_text'].endswith('<turn|>\n'))
        self.assertTrue(partial['rendered_text'].endswith('answer'))

    def test_historical_empty(self):
        r=record([dict(role='user',content='q'),dict(role='assistant',content=''),dict(role='user',content='q2'),dict(role='assistant',content='a')])
        x=render_record(r,self.t)
        start=x['rendered_text'].index('<|turn>model')
        end=x['rendered_text'].index('<|turn>user',start)
        self.assertTrue(all(not m for m,(a,b) in zip(x['loss_mask'],x['offsets']) if start<=a and b<=end))

    def test_multi_tool_external_mask(self):
        calls=[dict(id=str(i),type='function',function={'name':'f','arguments':{'n':i}}) for i in range(2)]
        r=record([dict(role='user',content='q'),dict(role='assistant',content='',tool_calls=calls),
                  dict(role='tool',content='result0',tool_call_id='0'),dict(role='tool',content='result1',tool_call_id='1'),dict(role='assistant',content='done')])
        x=render_record(r,self.t)
        self.assertEqual(len(x['external_spans']),2)
        for s,e in x['external_spans']:
            self.assertTrue(all(not m for m,(a,b) in zip(x['loss_mask'],x['offsets']) if a<e and b>s))
        final=render_record(record(r['conversations'][:2]),self.t)
        self.assertTrue(final['rendered_text'].endswith('<|tool_response>'))
        self.assertEqual(final['loss_mask'][-1],1)

    def test_prefill_and_merges(self):
        for prefix,continuation in [('prefix ','suffix'),('hel','lo'),('','answer')]:
            r=record([dict(role='user',content='q'),dict(role='assistant',content=prefix),dict(role='assistant',content=continuation)],generation_mode='explicit_assistant_prefill')
            r['generation_metadata']['request_settings']={'continue_final_message':True,'add_generation_prompt':False}
            try: x=render_record(r,self.t)
            except CompatibilityError as e:
                self.assertIn(str(e),('evaluation_character_prefix_mismatch','evaluation_token_prefix_mismatch','native_continuation_unsupported'))
                continue
            self.assertTrue(all(not m for m,(a,b) in zip(x['loss_mask'],x['offsets']) if a<x['generation_start']))
            self.assertEqual(x['prompt_ids'],x['input_ids'][:len(x['prompt_ids'])])

    def test_conflicting_settings(self):
        r=pair(); r['generation_metadata']['request_settings']={'enable_thinking':True,'chat_template_kwargs':{'enable_thinking':False}}
        with self.assertRaisesRegex(CompatibilityError,'conflicting_enable_thinking'): render_record(r,self.t)
        r=pair();r['generation_metadata']['request_settings']={'continue_final_message':True,'add_generation_prompt':True}
        with self.assertRaisesRegex(CompatibilityError,'conflicting_continuation'): render_record(r,self.t)

    def test_v1_ordinary_regression(self):
        r={'conversations':[dict(role='user',content='question'),dict(role='assistant',content='answer'),dict(role='user',content='again'),dict(role='assistant',content='reply')]}
        old=GeneralParser(self.t,TEMPLATE_REGISTRY.get('gemma4')).parse(r['conversations'],100000)
        new=preprocess_record(r,self.t,'gemma4',100000)
        for k in old:self.assertTrue(torch.equal(old[k],new[k]))
        robust=render_record(r,self.t)
        self.assertEqual(robust['input_ids'],old['input_ids'].tolist())
        self.assertEqual(robust['loss_mask'],old['loss_mask'].tolist())

    def test_long_truncation(self):
        r=pair('answer '*10000)
        full=render_record(r,self.t)
        self.assertGreater(len(full['input_ids']),8192)
        for n in (1,7,4096,8192):
            p=preprocess_record(r,self.t,'gemma4',n)
            self.assertEqual(p['input_ids'].tolist(),full['input_ids'][:n])
            self.assertEqual(p['loss_mask'].tolist(),full['loss_mask'][:n])

    def test_trainers_next_token_ownership(self):
        from deepspec.modeling.eagle3.loss import _build_next_token_position_mask
        from deepspec.modeling.dspark.common import build_anchor_candidate_mask
        m=torch.tensor([[0,1,1,0,0,1,1,0]])
        attention=torch.ones_like(m)
        e=_build_next_token_position_mask(loss_mask=m,attention_mask=attention).squeeze(-1)
        self.assertEqual(e.tolist(),[[1,1,0,0,1,1,0,0]])
        d=build_anchor_candidate_mask(seq_len=8,loss_mask=m)
        self.assertEqual(d.tolist(),[[False,True,False,False,False,True,False]])

    def test_snapshot_text_parts_and_missing_content(self):
        r=pair('ab')
        r['generation_metadata']['source_response_message']['content']=[{'type':'text','text':'a'},{'type':'text','text':'b'}]
        self.assertTrue(render_record(r,self.t)['invariants']['native_text_equal'])
        r['generation_metadata']['source_response_message']['content'][0]['text']='changed'
        with self.assertRaisesRegex(CompatibilityError,'source_snapshot_mismatch'):render_record(r,self.t)

    def test_false_setting_remains_distinct(self):
        r=pair(source_enable_thinking=False)
        x=render_record(r,self.t)
        self.assertNotIn('<|think|>',x['rendered_text'])
        self.assertIsNone(x['evaluation_reason'])
        self.assertEqual(x['strict_prefix_reason'],'evaluation_character_prefix_mismatch')

    def test_ignored_fields_and_empty_final_rejected(self):
        r=pair();r['conversations'][0]['name']='speaker'
        r=record(r['conversations'])
        with self.assertRaisesRegex(CompatibilityError,'non_tool_name'):render_record(r,self.t)
        with self.assertRaisesRegex(CompatibilityError,'empty_final'):render_record(pair(''),self.t)
        r=pair();r['generation_metadata']['request_settings']={'add_generation_prompt':False}
        with self.assertRaisesRegex(CompatibilityError,'conflicting_generation_prompt'):render_record(r,self.t)

    def test_evaluator_rejects_stale_manifest(self):
        import hashlib,struct
        from types import SimpleNamespace
        from deepspec.eval.base_evaluator import encode_litellm_instance
        r=pair();x=render_record(r,self.t)
        def h(ids):return hashlib.sha256(struct.pack('<'+'I'*len(ids),*ids)).hexdigest()
        r['_v2_expected_hashes']={'full_hash':h(x['input_ids']),'prompt_hash':h(x['prompt_ids'])}
        args=SimpleNamespace(enable_thinking=False,max_input_tokens=16384)
        self.assertEqual(encode_litellm_instance(r,1,self.t,args)[0].tolist(),x['prompt_ids'])
        r['_v2_expected_hashes']['full_hash']='stale'
        with self.assertRaises(ValueError):encode_litellm_instance(r,1,self.t,args)

    def test_native_schema_projection(self):
        from deepspec.data.gemma4_tools import METADATA, CONSTRAINTS
        base={'type':'function','function':{'name':'f','description':'test','parameters':{'type':'object','properties':{'x':{'type':'string'}}}}}
        probes={'default':'value','title':'title','minimum':1,'maximum':9,'minLength':1,'maxLength':9,
                'minItems':1,'maxItems':9,'format':'date','additionalProperties':False,'uniqueItems':True}
        for field,value in probes.items():
            tool=copy.deepcopy(base);tool['function']['parameters']['properties']['x'][field]=value
            before=copy.deepcopy(tool)
            x=render_record(pair(tools=[tool]),self.t)
            self.assertEqual(x['rendered_text'],render_record(pair(tools=[base]),self.t)['rendered_text'])
            self.assertTrue(any(f.endswith(':'+field) for f in x['adaptation_flags']))
            self.assertEqual(tool,before)
        tool=copy.deepcopy(base);tool['function']['strict']=True
        self.assertEqual(render_record(pair(tools=[tool]),self.t)['rendered_text'],render_record(pair(tools=[base]),self.t)['rendered_text'])
        tool=copy.deepcopy(base);tool['function']['parameters']['description']='root metadata'
        self.assertEqual(render_record(pair(tools=[tool]),self.t)['rendered_text'],render_record(pair(tools=[base]),self.t)['rendered_text'])

    def test_array_items_native_behavior(self):
        tool={'type':'function','function':{'name':'f','parameters':{'type':'object','properties':{'x':{'type':'array','items':{'type':'integer','minimum':3}}}}}}
        x=render_record(pair(tools=[tool]),self.t)
        self.assertIn('minimum:3',x['rendered_text'])
        self.assertFalse(any(f.endswith(':minimum') for f in x['adaptation_flags']))
        del tool['function']['parameters']['properties']['x']['items']
        self.assertTrue(render_record(pair(tools=[tool]),self.t)['invariants']['native_text_equal'])
        tool['function']['parameters']['properties']['x']['items']={'type':'object','additionalProperties':False}
        x=render_record(pair(tools=[tool]),self.t)
        self.assertIn('additionalProperties:false',x['rendered_text'])
        self.assertFalse(any(f.endswith(':additionalProperties') for f in x['adaptation_flags']))
        tool['function']['parameters']['properties']['x']['items']={'type':'array','items':{'type':'object','additionalProperties':False}}
        self.assertTrue(render_record(pair(tools=[tool]),self.t)['invariants']['native_text_equal'])

    def test_schema_references_and_essential_constraints_rejected(self):
        for field,value in [('$ref','#/$defs/X'),('anyOf',[{'type':'string'},{'type':'null'}]),('const','only'),('unknown_constraint',True)]:
            tool={'type':'function','function':{'name':'f','parameters':{'type':'object','properties':{'x':{'type':'string',field:value}}}}}
            with self.subTest(field=field),self.assertRaises(CompatibilityError):render_record(pair(tools=[tool]),self.t)

    def test_historical_text_and_tool_chronology(self):
        call={'id':'a','type':'function','function':{'name':'f','arguments':{}}}
        messages=[{'role':'user','content':'q'},{'role':'assistant','content':'I will call','tool_calls':[call]},
                  {'role':'tool','content':'external','tool_call_id':'a'},{'role':'assistant','content':'done'}]
        with self.assertRaisesRegex(CompatibilityError,'causal_reordering'):render_record(record(messages),self.t)
        messages[1]['content']='  '
        messages[1]['reasoning']='call rationale'
        x=render_record(record(messages),self.t)
        self.assertIn('call rationale',x['rendered_text'])
        self.assertTrue(x['external_spans'])
        messages[1]['content']=''
        messages.insert(1,{'role':'assistant','content':'I will call'})
        x=render_record(record(messages),self.t)
        self.assertLess(x['rendered_text'].index('I will call'),x['rendered_text'].index('external'))

    def test_system_stack_and_priority(self):
        messages=[{'role':'system','content':'one'},{'role':'system','content':'two'},
                  {'role':'user','content':'q'},{'role':'assistant','content':'a'}]
        original=copy.deepcopy(messages);x=render_record(record(messages),self.t)
        self.assertIn('one\n\ntwo',x['rendered_text']);self.assertEqual(messages,original)
        messages[1]['role']='developer'
        with self.assertRaisesRegex(CompatibilityError,'noninitial_instruction'):render_record(record(messages),self.t)

    def test_native_inference_independent_of_heldout_response(self):
        first=render_record(pair('first'),self.t)
        second=render_record(pair('different',finish_reason='length'),self.t)
        self.assertEqual(first['prompt_ids'],second['prompt_ids'])
        self.assertIsNone(first['evaluation_reason'])
        self.assertIsNotNone(first['strict_prefix_reason'])
        self.assertNotIn('<|think|>',first['rendered_text'])

    def test_eagle_loss_dispatch_labels_and_masks(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from deepspec.modeling.eagle3 import loss as module
        n=8; ownership=torch.tensor([[0,1,1,0,0,1,1,0]])
        teacher=torch.full((1,n,n+1),-100.)
        for i in range(n):teacher[0,i,i+1]=100.
        def model(**kw):
            if kw.get('target_logits_only'):return teacher
            return SimpleNamespace(hidden_states=kw['hidden_states'],draft_logits=torch.zeros_like(teacher))
        captured=[]
        def fused(logits,probs,mask,normalizer):
            labels=probs.argmax(-1)
            # Token IDs encode source positions in this synthetic fixture.
            extended=torch.cat([ownership,torch.zeros((1,1),dtype=torch.long)],1)
            self.assertTrue(torch.equal(mask.squeeze(-1).long(),extended.gather(1,labels)))
            captured.append(mask.clone())
            return logits.new_zeros(())
        batch=dict(input_ids=torch.arange(n).unsqueeze(0),loss_mask=ownership,attention_mask=torch.ones_like(ownership),
                   target_hidden_states=torch.zeros(1,n,2),target_last_hidden_states=torch.zeros(1,n,2))
        with patch.object(module,'add_metric'),patch.object(module.FusedLogSoftmaxLoss,'apply',side_effect=fused):
            module.compute_eagle3_loss(model=model,batch=batch,ttt_length=3,step_loss_decay=.8)
        self.assertEqual(len(captured),3)

    def test_train_only_manifest_and_provenance(self):
        import tempfile
        from deepspec.data.gemma4_provenance import EligibleTrainingDataset, implementation_identity, verify_cache_provenance, file_digest
        class Dataset(list):
            def close(self):pass
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp); source=d/'train.jsonl';source.write_text('{}\n')
            for name in ('chat_template.jinja','tokenizer.json','tokenizer_config.json','config.json'):(d/name).write_text('{}')
            manifest=dict(target_model_name_or_path=temp,parser_identity=implementation_identity(temp),
                source_datasets=[dict(path=str(source),sha256=file_digest(source),schema_versions=['1.0'])])
            verify_cache_provenance(manifest)
            (d/'chat_template.jinja').write_text('changed')
            with self.assertRaises(ValueError):verify_cache_provenance(manifest)
            from deepspec.data.gemma4_protocol import PARSER_VERSION
            root=Path(__file__).resolve().parents[2]/'deepspec/data'
            (d/'stats.json').write_text(json.dumps(dict(status='complete',parser_version=PARSER_VERSION,
                parser_sha256=file_digest(root/'gemma4_protocol.py'),tool_policy_sha256=file_digest(root/'gemma4_tools.py'))))
            path=d/'eligible.jsonl';path.write_text(json.dumps(dict(source_row=1,split='validation',full_hash='hash'))+'\n')
            with self.assertRaises(ValueError):EligibleTrainingDataset(Dataset([dict(schema_version='2.0',source_row=1)]),path)
            path.write_text(json.dumps(dict(source_row=1,split='train',full_hash='hash'))+'\n')
            selected=EligibleTrainingDataset(Dataset([dict(schema_version='2.0',source_row=1),dict(schema_version='2.0',source_row=2)]),path)
            self.assertEqual(len(selected),1)
            self.assertEqual(selected[0]['_expected_training_hash'],'hash')
            selected.close()  # Same lifecycle call used by prepare_target_cache.
            from importlib.metadata import version
            validation=json.loads((d/'stats.json').read_text())
            validation.update(transformers_version=version('transformers'),tokenizers_version=version('tokenizers'),
                hashes={str(d/name):file_digest(d/name) for name in ('chat_template.jinja','tokenizer.json','tokenizer_config.json')})
            (d/'stats.json').write_text(json.dumps(validation))
            EligibleTrainingDataset(Dataset([dict(schema_version='2.0',source_row=1)]),path,model=d)
            (d/'tokenizer_config.json').write_text('changed')
            with self.assertRaises(ValueError):EligibleTrainingDataset(Dataset([dict(schema_version='2.0',source_row=1)]),path,model=d)


if __name__=='__main__': unittest.main(verbosity=2)
