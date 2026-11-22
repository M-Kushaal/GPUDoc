"""Idempotently recalibrate sampling from existing annotations; source untouched."""
import argparse,json
from collections import Counter
from pathlib import Path
import orjson
from reveal_factual import sampling_weights
p=argparse.ArgumentParser(description=__doc__);p.add_argument('metadata',type=Path);a=p.parse_args()
rows=[orjson.loads(l)['outcomes'] for l in (a.metadata/'train-annotations.jsonl').open('rb')]
w,raw=sampling_weights(rows);weighted=Counter()
for wi,r in zip(w,rows):
 for k,v in r.items():weighted[k]+=wi*v
policy='equal-task/equal-outcome fractional multiplicative calibration (400 iterations), hard 20x mean cap; infeasible targets approximate'
plan=json.loads((a.metadata/'sampling.json').read_text());plan.update(weights=w,raw_outcome_mass=raw,expected_sampled_outcome_mass=dict(weighted),weight_cap=20,policy=policy);plan.pop('weight_cap_before_final_normalization',None)
(a.metadata/'sampling.json').write_bytes(orjson.dumps(plan,option=orjson.OPT_INDENT_2))
m=json.loads((a.metadata/'manifest.json').read_text());m['policy']=policy;m['absent_training_recommendations']=[k for k in ['CHECK_THERMAL_LIMITS','CHECK_BATCH_DELIVERY','CHECK_CLOCK_POLICY','CHECK_MEMORY_FOOTPRINT','CHECK_DEVICE_SKEW'] if 'Q6/'+k not in raw];(a.metadata/'manifest.json').write_text(json.dumps(m,indent=2))
report={}
for t in ['Q1','Q2','Q3','Q4','Q6']:
 before=sum(v for k,v in raw.items() if k.startswith(t+'/'));after=sum(v for k,v in weighted.items() if k.startswith(t+'/'))
 report[t]={k.split('/')[1]:{'original_percent':100*v/before,'weighted_percent':100*weighted[k]/after} for k,v in raw.items() if k.startswith(t+'/')}
(a.metadata/'sampling-exposure.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
