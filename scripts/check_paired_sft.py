import hashlib,json,sys
from collections import Counter
from pathlib import Path
import orjson,torch
from model import batch
from reveal_labels import dips,measure
from score_reveal_focus import assess
from reveal_factual import token_mask
from transformers import AutoTokenizer

root=Path(sys.argv[1])
assert not torch.cuda.is_available()
tok=AutoTokenizer.from_pretrained('/mnt/shared/models/llama-3.2-1b',local_files_only=True)
stats=json.loads((root/'train/scaler.json').read_text())
report={}
for split in ['train','real','edited','regression']:
    path=root/split/('train.jsonl' if split=='train' else 'validation.jsonl')
    h=hashlib.sha256();counts=Counter();ids=set()
    for line in path.open('rb'):
        h.update(line);r=orjson.loads(line)
        assert r['id'] not in ids and r['split']==('train' if split=='train' else 'validation')
        ids.add(r['id'])
        if 'original_fact' in r:
            f=r['original_fact']; key=f['feature']; c=r['channels'][key]
            assert measure(c['raw'],f['metric'])['delta']==f['delta']
            assert assess(r['answer'],r['focus_fact'])['complete_fact_correct']
            for c in r['channels'].values():
                scale=stats[c['scaler_key']]
                assert len(c['raw'])==len(c['z']) and all(abs(x-(y*scale['scale']+scale['mean']))<1e-4 for x,y in zip(c['raw'],c['z']))
            counts[f['status']]+=1
        if r['task']=='Q2':
            for f in r['reference']['rows']:
                if f['eligible']:assert dips(r['channels'][f['feature']]['raw'],r['cadence_s'])['events']==f['events']
        if counts[r['task']]==0:
            b=batch(r,stats)[0];assert torch.isfinite(b['time_series']).all()
        if split=='train':
            _,mask=token_mask(tok,r['answer']);assert any(mask)
        counts[r['task']]+=1
    report[split]=dict(rows=len(ids),sha256=h.hexdigest(),counts=counts)
print(json.dumps(report,indent=2))
