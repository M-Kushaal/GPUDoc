"""Conservative GPU/feature-attributed Q1 direction and reading scorer."""
import argparse,json,re
from collections import Counter,defaultdict
from pathlib import Path
from reveal_labels import feature_name

ALIASES={'gpu_util':['utilization','GPU utilization'],'gpu_power':['power draw','power'],'gpu_temp':['temperature','GPU temperature'],'gpu_clock':['SM clock'],'gpu_mem_used':['memory used','GPU memory used'],'gpu_mem_util':['memory utilization','GPU memory utilization'],'gpu_mem_clock':['memory clock'],'gpu_mem_temp':['memory temperature'],'gpu_fan':['fan speed'],'gpu_graphics_clock':['graphics clock']}
lookup={alias.lower():metric for metric,aliases in ALIASES.items() for alias in aliases}
SIGNAL=re.compile(r'\bGPU\s*(\d+)\s+(?:showed the (?:lowest|highest) (?:GPU )?)?('+ '|'.join(re.escape(x) for x in sorted(lookup,key=len,reverse=True))+r')\b',re.I)
NUM=r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)'
UNIT=r'(?:percentage points|degC|°C|C|MHz|MiB|W|%|pp)'
READINGS=re.compile(r'\bfrom\s+('+NUM+r')\s*('+UNIT+r')?\s+to(?:\s+|$)('+NUM+r')?(?:\s*('+UNIT+r'))?',re.I)

def load(path):
 result={}
 for line in Path(path).open():
  r=json.loads(line)
  if r['id'] in result:raise ValueError('Duplicate ID: '+r['id'])
  result[r['id']]=r
 return result

def parse_direction(text):
 s=text.lower();values=set()
 if re.search(r'\b(?:rose|increased|rising|an increase)\b',s):values.add('up')
 if re.search(r'\b(?:fell|decreased|declined|falling|a decrease)\b',s):values.add('down')
 if re.search(r'\b(?:stayed|remained)\s+(?:roughly\s+)?(?:steady|stable|flat|within the stability threshold)|\bno (?:sustained )?change\b|\bwas stable\b',s):values.add('stable')
 ambiguous=bool(re.search(r'\b(?:no stable change|stable change)\b',s))
 return values,ambiguous

def assess(text,fact):
 requested_gpu=re.match(r'gpu(\d+)_',fact['feature']).group(1);metric=fact['metric']
 hits=list(SIGNAL.finditer(text));parts=[];mentioned=[]
 for i,m in enumerate(hits):
  gpu=m.group(1);met=lookup[m.group(2).lower()];mentioned.append({'gpu':gpu,'metric':met})
  if gpu==requested_gpu and met==metric:
   clause=text[m.start():hits[i+1].start() if i+1<len(hits) else len(text)]
   if re.search(r'No qualifying changes in\s*$',text[:m.start()],re.I):clause='no change '+clause
   # Keep following sentences until the next explicitly named signal so
   # a later pronoun claim ('It fell') cannot hide a contradiction.
   parts.append(clause)
 values=set();ambiguous=False
 for clause in parts:
  v,a=parse_direction(clause);values.update(v);ambiguous|=a
 conflict=len(values)>1 or ambiguous
 guess=next(iter(values)) if len(values)==1 and not conflict else None
 if not text.strip():category='blank'
 elif conflict:category='ambiguous_or_conflicting'
 elif guess:category='correct' if guess==fact['status'] else 'wrong_direction'
 elif not parts and mentioned:
  category='wrong_gpu' if any(x['metric']==metric and x['gpu']!=requested_gpu for x in mentioned) else 'wrong_feature'
 else:category='insufficient_text'
 expected_unit={'degC':'°c'}.get(fact['unit'],fact['unit'].lower())
 # Reference Q1 'unit' is a delta unit, so physical utilization readings use %.
 if metric in ('gpu_util','gpu_mem_util','gpu_fan'):expected_unit='%'
 def canon(unit):return '°c' if unit and unit.lower() in ('degc','°c','c') else unit.lower() if unit else None
 measurements=[]
 for part in parts:
  for m in READINGS.finditer(part):
   before,bu,after,au=m.groups();bu=canon(bu);au=canon(au)
   # A final '.' is potentially a clipped decimal; require an explicit physical unit.
   if after is not None and au and bu is None:bu=au
   measurements.append((float(before),bu,float(after) if after is not None and au else None,au))
 result={'category':category,'direction':guess,'direction_correct':guess==fact['status'],'requested_signal_present':bool(parts),'single_requested_signal_only':bool(parts) and all(x['gpu']==requested_gpu and x['metric']==metric for x in mentioned),'mentioned':mentioned,'clauses':parts,'before':'absent','after':'absent','unit':'absent','tolerance':0.005000001,'possible_truncation_heuristic':bool(text.strip()) and not text.rstrip().endswith(('.', '!', '?'))}
 for pos,key in [(0,'before'),(2,'after')]:
  supplied=[(m[pos],m[pos+1]) for m in measurements if m[pos] is not None and m[pos+1] is not None]
  if supplied:result[key]='correct' if all(abs(v-fact[key])<=result['tolerance'] for v,u in supplied) else 'wrong'
 units=[u for m in measurements for u in (m[1],m[3]) if u]
 if units:result['unit']='correct' if all(u==expected_unit for u in units) else 'wrong'
 result['complete_fact_correct']=bool(parts) and result['direction_correct'] and result['before']==result['after']==result['unit']=='correct'
 return result

def summarize(assessments):
 counts=Counter({k:0 for k in ['correct','wrong_direction','wrong_gpu','wrong_feature','ambiguous_or_conflicting','blank','insufficient_text','before_correct','before_wrong','before_absent','after_correct','after_wrong','after_absent','unit_correct','unit_wrong','unit_absent']});by=defaultdict(Counter)
 for r in assessments:
  a=r['assessment'];c=by[r['reference']['status']];c['total']+=1;c[a['category']]+=1
  counts['total']+=1;counts[a['category']]+=1;counts['requested_signal_present']+=a['requested_signal_present'];counts['single_requested_signal_only']+=a['single_requested_signal_only'];counts['complete_fact_correct']+=a['complete_fact_correct']
  for k in ['before','after','unit']:counts[k+'_'+a[k]]+=1
  counts['possible_truncation_heuristic']+=a['possible_truncation_heuristic']
 return {'overall':dict(counts),'by_true_direction':{k:dict(v) for k,v in by.items()},'interpretation':'All-example denominators; absent readings are not credited. Values are scored separately from units; complete-fact correctness requires attribution, direction, both values within 0.005000001 physical units, and correct units. Truncation is heuristic, not proven.'}

def score(refs_path,pred_path,out):
 refs=load(refs_path);preds=load(pred_path)
 if refs.keys()!=preds.keys():raise ValueError('Missing/unknown prediction IDs')
 rows=[]
 for key,row in refs.items():
  pred=preds[key]
  if pred.get('question',row['question'])!=row['question']:raise ValueError('Prompt mismatch '+key)
  fact=row['focus_fact'] if 'focus_fact' in row else row['reference']
  rows.append({'id':key,'question':row['question'],'reference':fact,'prediction':pred['prediction'],'assessment':assess(pred['prediction'],fact)})
 out.mkdir(parents=True,exist_ok=False)
 (out/'metrics.json').write_text(json.dumps(summarize(rows),indent=2))
 with (out/'assessments.jsonl').open('w') as f:
  for r in rows:f.write(json.dumps(r)+'\n')
 print(json.dumps(summarize(rows),indent=2));return rows

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('references',type=Path);p.add_argument('predictions',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();score(a.references,a.predictions,a.out)
