"""Fixed 1200-draw all-task continuation pilot plus frozen 90-signal development set."""
import argparse,hashlib,json,random,shutil
from collections import Counter,defaultdict
from pathlib import Path
import orjson
from transformers import AutoTokenizer
from reveal_factual import outcomes,spans,token_mask,answer_hash
from reveal_labels import feature_name,METRICS,operator_text,measure


def focused(row,fact):
 r=dict(row);r['original_id']=row.get('original_id',row['id']);r['focus_fact']=fact
 name=feature_name(fact);unit=METRICS[fact['metric']][1];unit='°C' if unit=='degC' else unit
 r['question']=(f"Compare the first-half and second-half medians of {name}. Treat an absolute change at or below {fact['deadband']} {fact['unit']} as stable. "
                f"Answer with one complete sentence about {name} only: say whether it rose, fell, or stayed roughly steady, and give both medians in {unit}. Keep the other channels as context.")
 r['reference']={'rows':[fact],'provenance':'deterministic_rule'}
 r['answer']=operator_text(r,r['reference']);r['example_kind']='focused_q1'
 # Original full waveform bundle and feature ordering intentionally preserved.
 return r


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('probe',type=Path);p.add_argument('original_eval',type=Path);p.add_argument('out',type=Path);p.add_argument('--base',type=Path,required=True);p.add_argument('--seed',type=int,default=17);a=p.parse_args()
 a.out.mkdir(parents=True,exist_ok=False);rng=random.Random(a.seed);pools=defaultdict(list);offset=0;digest=hashlib.sha256();groups=set()
 with (a.source/'train.jsonl').open('rb') as f:
  for line in f:
   digest.update(line);r=orjson.loads(line);assert r['split']=='train';groups.add(r['group']);member=(offset,r['id']);offset+=len(line)
   if r['task']=='Q1':
    for fact in r['reference']['rows']:
     if fact['status'] in ['up','down','stable']:pools['focus/'+fact['status']].append((*member,fact['feature']))
    pools['original/Q1'].append((*member,None))
   else:
    for key in outcomes(r):pools['original/'+key].append((*member,None))
 quotas={'focus/up':200,'focus/down':200,'focus/stable':200,'original/Q1':120,'original/Q2/dip':60,'original/Q2/near_miss':60,'original/Q2/quiet':60,'original/Q3/winner':34,'original/Q3/tie':33,'original/Q3/neither_changed':33,'original/Q4/up':25,'original/Q4/down':25,'original/Q4/no_qualifying_change':25,'original/Q4/insufficient_evidence':25}
 q6=sorted(k for k in pools if k.startswith('original/Q6/'));assert len(q6)==4
 quotas.update({k:25 for k in q6});assert sum(quotas.values())==1200
 draws=[]
 for key,count in quotas.items():
  if not pools[key]:raise ValueError('Missing training pool '+key)
  # Without replacement within a stratum when possible; explicit repeats if scarce.
  selected=rng.sample(pools[key],count) if len(pools[key])>=count else rng.choices(pools[key],k=count)
  draws.extend((key,*item) for item in selected)
 rng.shuffle(draws)
 tok=AutoTokenizer.from_pretrained(a.base,local_files_only=True,use_fast=True);summary=Counter();windows=Counter();runs=set();hashes=Counter();feature_counts=Counter();annotations=[]
 with (a.source/'train.jsonl').open('rb') as src,(a.out/'train.jsonl').open('wb') as dst:
  for i,(stratum,pos,original_id,feature) in enumerate(draws):
   src.seek(pos);original=orjson.loads(src.readline());assert original['id']==original_id
   r=focused(original,next(f for f in original['reference']['rows'] if f['feature']==feature)) if feature else dict(original,original_id=original_id,example_kind='original_paragraph')
   r['id']=original_id+'/focuspilot/'+str(i);r['training_stratum']=stratum;r['source_byte_offset']=pos
   dst.write(orjson.dumps(r)+b'\n');ann=spans(r['answer']);ids,mask=token_mask(tok,r['answer'],ann);assert any(mask)
   annotations.append({'id':r['id'],'answer_sha256':answer_hash(r['answer']),'spans':ann,'tokens':len(ids)+1,'factual_tokens':sum(mask)})
   summary[stratum]+=1;windows[original_id]+=1;runs.add(r['run']);hashes[r['waveform_hash']]+=1;feature_counts[str(r['feature_count'])]+=1
 with (a.out/'train-annotations.jsonl').open('w') as f:
  for r in annotations:f.write(json.dumps(r)+'\n')
 shutil.copyfile(a.source/'scaler.json',a.out/'scaler.json')
 (a.out/'focused-eval').mkdir();(a.out/'original-eval').mkdir()
 probe=[orjson.loads(l) for l in a.probe.open('rb')];original_eval={r['id']:r for r in map(orjson.loads,(a.original_eval/'validation.jsonl').open('rb'))}
 valgroups=set()
 with (a.out/'focused-eval/validation.jsonl').open('wb') as f:
  for old in probe:
   original_id,feature=old['id'].rsplit('/',1);original=original_eval[original_id];fact=old['reference']
   assert next(x for x in original['reference']['rows'] if x['feature']==feature)==fact
   r=focused(original,fact);r['id']=old['id'];r['probe_original_question']=old['question'];assert r['split']=='validation';valgroups.add(r['group']);f.write(orjson.dumps(r)+b'\n')
 assert not groups&valgroups
 shutil.copyfile(a.out/'focused-eval/validation.jsonl',a.out/'validation.jsonl')
 shutil.copyfile(a.original_eval/'validation.jsonl',a.out/'original-eval/validation.jsonl')
 for d in ['focused-eval','original-eval']:shutil.copyfile(a.source/'scaler.json',a.out/d/'scaler.json')
 m={'seed':a.seed,'training_draws':1200,'mixture':dict(summary),'training_feature_counts':dict(feature_counts),'unique_original_ids':len(windows),'unique_source_window_hashes':len(hashes),'max_original_id_repeats':max(windows.values()),'max_source_window_hash_repeats':max(hashes.values()),'recordings':len(runs),'train_groups':sorted(groups),'validation_groups':sorted(valgroups),'group_disjoint':True,'source_train_sha256':digest.hexdigest(),'focused_validation_rows':len(probe),'original_validation_rows':len(original_eval),'test_opened':False,'warm_start':'/mnt/shared/gpudoc/runs/factual-balanced-pilot-2c73Fh/factual-lora/best.pt','learning_rate':2e-5,'epochs_first_launch':1,'epoch_draws':1200,'accumulation':4,'factual_weight':3,'lora':{'r':8,'alpha':16,'dropout':0.05,'targets':['q_proj','v_proj']},'limitations':['Q6 thermal/clock-policy labels absent from original training.','Q4/Q6 coverage constraints unchanged.','Development evaluation reuses inspected windows; not untouched final test.','Mixed-outcome paragraph rows can belong to multiple sampling strata.','Repeated waveform derivatives are intentional training exposure; no derivatives cross splits.']}
 (a.out/'manifest.json').write_text(json.dumps(m,indent=2));print(json.dumps(m,indent=2))

if __name__=='__main__':main()
