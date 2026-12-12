"""Content identities for parser, target tokenizer/template, and cache sources."""
import hashlib
from pathlib import Path


def file_digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def implementation_identity(model):
    from importlib.metadata import version
    root=Path(__file__).parent
    return {'runtime':{name:version(name) for name in ('transformers','tokenizers')},
            'implementation':{name:file_digest(root/name) for name in ('gemma4_protocol.py','gemma4_tools.py','gemma4_provenance.py','parser.py')},
            'target':{name:file_digest(Path(model)/name) for name in ('chat_template.jinja','tokenizer.json','tokenizer_config.json','config.json')}}


def verify_cache_provenance(manifest):
    if manifest.get('parser_identity') != implementation_identity(manifest['target_model_name_or_path']):
        raise ValueError('Gemma parser/tokenizer/template identity changed')
    for source in manifest['source_datasets']:
        if file_digest(source['path']) != source['sha256']:
            raise ValueError('Gemma source dataset identity changed')
    if any('2.0' in s['schema_versions'] for s in manifest['source_datasets']):
        eligibility=manifest.get('training_eligibility')
        if not eligibility or file_digest(eligibility['path']) != eligibility['sha256']:
            raise ValueError('Gemma training eligibility provenance missing or changed')


class EligibleTrainingDataset:
    """Views original train-split IDs only; no records copied to other splits."""
    def __init__(self, dataset, manifest_path, model=None):
        import json
        from deepspec.data.gemma4_protocol import PARSER_VERSION
        stats_path=Path(manifest_path).parent/'stats.json'
        with stats_path.open() as f:stats=json.load(f)
        root=Path(__file__).parent
        if (stats.get('status')!='complete' or stats.get('parser_version')!=PARSER_VERSION
            or stats.get('parser_sha256')!=file_digest(root/'gemma4_protocol.py')
            or stats.get('tool_policy_sha256')!=file_digest(root/'gemma4_tools.py')):
            raise ValueError('Stale or incomplete training eligibility validation')
        if model is not None:
            from importlib.metadata import version
            if any(stats.get(name+'_version')!=version(name) for name in ('transformers','tokenizers')):
                raise ValueError('Training eligibility tokenizer runtime changed')
            recorded={Path(path).name:digest for path,digest in stats['hashes'].items()}
            for name in ('chat_template.jinja','tokenizer.json','tokenizer_config.json'):
                if recorded.get(name)!=file_digest(Path(model)/name):
                    raise ValueError('Training eligibility target tokenizer/template changed')
        eligible={}
        with open(manifest_path) as f:
            for line in f:
                r=json.loads(line)
                if r['split']!='train' or r['source_row'] in eligible or not r.get('full_hash'):
                    raise ValueError('Training manifest must contain unique original train rows only')
                eligible[r['source_row']]=r['full_hash']
        self.dataset=dataset; self.indices=[]; self.hashes=[]
        seen=set()
        for index in range(len(dataset)):
            row=dataset[index]; key=row.get('source_row')
            if row.get('schema_version')!='2.0':
                raise ValueError('V2 eligibility cannot be mixed with unversioned input')
            if key in eligible:
                if key in seen:raise ValueError('Duplicate eligible source row')
                seen.add(key);self.indices.append(index);self.hashes.append(eligible[key])
        if not self.indices:raise ValueError('No eligible train rows in input')
        dataset.close()

    def __len__(self):return len(self.indices)

    def close(self):
        self.dataset.close()

    def __getitem__(self,index):
        row=dict(self.dataset[self.indices[index]])
        row['_expected_training_hash']=self.hashes[index]
        return row
