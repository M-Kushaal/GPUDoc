"""Join exact saved probe IDs to original validation and recompute Q1 facts."""
import argparse,json
from pathlib import Path
from reveal_labels import measure
from score_reveal_focus import load,assess,summarize
p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('original_validation',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=False,parents=True)
refs=load(a.inputs/'direction-probe-nDq36p_validation.jsonl');short=load(a.inputs/'direction-probe-nDq36p_predictions.jsonl');paragraph=load(a.inputs/'factual-lora-validation.jsonl');source=load(a.original_validation)
assert len(refs)==90 and refs.keys()==short.keys();results={k:[] for k in ['short','paragraph']}
for key,r in refs.items():
 original_id,feature=key.rsplit('/',1);original=source[original_id];fact=r['reference']
 assert feature==fact['feature'] and original['split']=='validation'
 assert next(f for f in original['reference']['rows'] if f['feature']==feature)==fact
 assert all(measure(original['channels'][feature]['raw'],fact['metric'])[k]==fact[k] for k in ['before','after','delta','status','deadband','unit'])
 assert original['channels']==r['channels'] and short[key]['question']==r['question']
 for mode,text in [('short',short[key]['prediction']),('paragraph',paragraph[original_id]['prediction'])]:
  results[mode].append({'id':key,'original_id':original_id,'question':r['question'] if mode=='short' else original['question'],'reference':fact,'prediction':text,'assessment':assess(text,fact)})
report={mode:summarize(rows) for mode,rows in results.items()};report['joins_verified']=True
(a.out/'diagnosis.json').write_text(json.dumps(report,indent=2))
for mode,rows in results.items():
 with (a.out/(mode+'-assessments.jsonl')).open('w') as f:
  for r in rows:f.write(json.dumps(r)+'\n')
print(json.dumps(report,indent=2))
