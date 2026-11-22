"""Select a reproducible validation slice balanced across observed task outcomes."""
import json
from collections import defaultdict, Counter
from pathlib import Path
import random
import shutil

source=Path('/mnt/shared/datasets/reveal-sft-waveform-only-v1')
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--split', choices=['validation','test'], default='validation')
parser.add_argument('--out', type=Path, default=Path('/mnt/shared/gpudoc/runs/full-waveform-sft-7qAJz5/eval-data'))
args=parser.parse_args()
out=args.out
out.mkdir(parents=True, exist_ok=True)
split_file=args.split+'.jsonl'
rng=random.Random(17)
pools=defaultdict(list)
seen=Counter()
with (source/split_file).open() as stream:
 for row in map(json.loads,stream):
  ref=row['reference']
  if row['task']=='Q6':
   outcome=ref['preferred'] or 'abstain'
  elif row['task']=='Q2':
   outcome='dip' if any(f.get('events') for f in ref['rows']) else 'quiet'
  else:
   outcome=','.join(sorted({f['status'] for f in ref['rows']}))
  key=(row['task'],row['feature_count'],outcome)
  seen[key]+=1
  pool=pools[key]
  if len(pool)<10:pool.append(row)
  else:
   slot=rng.randrange(seen[key])
   if slot<10:pool[slot]=row
selected={}
for key,pool in sorted(pools.items()):
 for row in pool:selected[row['id']]=row
with (out/split_file).open('x') as f:
 for row in selected.values():print(json.dumps(row),file=f)
shutil.copyfile(source/'scaler.json',out/'scaler.json')
(out/'selection.json').write_text(json.dumps(dict(split=args.split,seed=17,method='Reservoir up to 10 per task, feature count, and observed outcome',
 rows=len(selected),strata={'/'.join(map(str,k)):len(v) for k,v in pools.items()}),indent=2)+'\n')
print(len(selected),'selected')
