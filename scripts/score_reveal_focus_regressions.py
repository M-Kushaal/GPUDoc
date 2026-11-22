"""Matched original-268 audit; conservative parser metrics with coverage."""
import argparse,json,re
from pathlib import Path
from collections import Counter,defaultdict
from score_reveal_focus import load
from score_reveal_facts import score_row
from reveal_factual import outcomes
p=argparse.ArgumentParser();p.add_argument('references',type=Path);p.add_argument('predictions',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
refs=load(a.references);pred=load(a.predictions)
if refs.keys()!=pred.keys():raise ValueError('Missing/unknown IDs')
counts=defaultdict(Counter);reviews=[]
for key,r in refs.items():
 pr=pred[key];assert pr['question']==r['question'] and pr['answer']==r['answer']
 out=score_row(r,pr);c=counts[r['task']];c['rows']+=1;c['blank']+=not pr['prediction'].strip()
 if r['task']=='Q2':
  bucket=next(iter(outcomes(r))).split('/')[1];c[bucket+'_rows']+=1;c['parsed']+=out['parsed']
  c[bucket+'_predicted_dip']+=out['predicted_positive'] is True
  events=[(float(x),float(y)) for x,y in re.findall(r'(?:dipped at|was already low at) ([\d.]+) s and stayed low for (?:at least )?([\d.]+) s',pr['prediction'])]
  expected=[(e['start_s'],e['duration_s']) for f in r['reference']['rows'] for e in f.get('events',[])]
  c['generated_complete_event_statements']+=len(events)
  if out['parsed'] and out['predicted_positive']:
   for start,duration in expected:
    c['correct_onset_events']+=any(abs(x-start)<1e-6 for x,y in events)
    c['correct_duration_at_correct_onset_events']+=any(abs(x-start)<1e-6 and abs(y-duration)<1e-6 for x,y in events)
  c['reference_events']+=out['reference_events'];c['exact_onset_and_duration_events']+=out['exact_time_duration_events'] if out['parsed'] and out['predicted_positive'] else 0
 elif r['task']=='Q6':
  c['parsed']+=out['parsed'];c['acceptable']+=out['acceptable'];category='supported' if r['reference']['preferred'] else 'abstention'
  c[category+'_rows']+=1;c[category+'_correct']+=out['acceptable']
 else:
  for f in out['facts']:
   c['features']+=1;c['canonical_statement_present']+=f['exact_fact']
   if 'predicted_status' in f:c['status_parsed']+=f['predicted_status'] is not None;c['status_correct']+=f['status_correct']
 reviews.append({'id':key,'task':r['task'],'reference':r['reference'],'prediction':pr['prediction'],'assessment':out})
a.out.mkdir(parents=True,exist_ok=False)
(a.out/'metrics.json').write_text(json.dumps({'counts':{k:dict(v) for k,v in counts.items()},'interpretation':'Canonical presence is supplementary, may miss paraphrases and does not exclude contradictions. Blanks remain in total denominators. Q6 candidate reference benchmark is 50/66 acceptable.'},indent=2))
with (a.out/'review.jsonl').open('w') as f:
 for r in reviews:f.write(json.dumps(r)+'\n')
print((a.out/'metrics.json').read_text())
