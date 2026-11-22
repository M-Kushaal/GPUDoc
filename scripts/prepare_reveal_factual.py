"""Prepare immutable-source sidecars for balanced, factual-loss SFT. CPU only."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import random
from pathlib import Path
import orjson
from transformers import AutoTokenizer
from reveal_factual import answer_hash, outcomes, sampling_weights, spans, token_mask
from reveal_labels import operator_text


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('source',type=Path);p.add_argument('out',type=Path)
 p.add_argument('--base',type=Path,required=True);p.add_argument('--seed',type=int,default=17)
 p.add_argument('--validation-per-stratum',type=int,default=6)
 args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
 tok=AutoTokenizer.from_pretrained(args.base,local_files_only=True,use_fast=True)
 memberships=[];summary={};validation={};rng=random.Random(args.seed);allids=set();groups={}
 for split in ('train','validation'):
  digest=hashlib.sha256();counts=Counter();span_counts=Counter();fact_tokens=total_tokens=0;seen=set();gs=set();reservoir=defaultdict(list);sizes=Counter()
  target=(args.out/(split+'-annotations.jsonl')).open('wb')
  with (args.source/(split+'.jsonl')).open('rb') as stream:
   for index,line in enumerate(stream):
    digest.update(line);row=orjson.loads(line)
    assert row['split']==split and row['id'] not in seen and row['id'] not in allids
    seen.add(row['id']);gs.add(row['group'])
    assert operator_text(row,row['reference'])==row['answer'],row['id']
    m=outcomes(row);annotations=spans(row['answer']);ids,mask=token_mask(tok,row['answer'],annotations)
    assert any(mask),('No factual spans',row['id'])
    assert tok.bos_token_id not in ids and tok.eos_token_id not in ids
    for s in annotations:assert row['answer'][s['start']:s['end']]==s['text']
    ann={'id':row['id'],'index':index,'answer_sha256':answer_hash(row['answer']),'spans':annotations,'outcomes':m,'tokens':len(ids)+1,'factual_tokens':sum(mask)}
    target.write(orjson.dumps(ann)+b'\n');span_counts.update(s['kind'] for s in annotations)
    fact_tokens+=sum(mask);total_tokens+=len(ids)+1;counts.update(m)
    if split=='train':memberships.append(m)
    else:
     # A declared development subset, not a replacement for full validation.
     label=max(m,key=m.get);key=row['task']+'/'+str(row['feature_count'])+'/'+label
     sizes[key]+=1;items=reservoir[key]
     if len(items)<args.validation_per_stratum:items.append({'id':row['id'],'index':index})
     else:
      j=rng.randrange(sizes[key])
      if j<len(items):items[j]={'id':row['id'],'index':index}
    if (index+1)%20000==0:print(split,index+1,flush=True)
  target.close();allids.update(seen);groups[split]=gs
  summary[split]={'rows':index+1,'source_sha256':digest.hexdigest(),'outcome_mass':dict(counts),'span_counts':dict(span_counts),'factual_tokens':fact_tokens,'total_tokens_including_eos':total_tokens,'groups':sorted(gs)}
  if split=='validation':validation={k:v for k,v in sorted(reservoir.items())}
 assert not groups['train']&groups['validation']
 weights,totals=sampling_weights(memberships)
 weighted=Counter()
 for w,m in zip(weights,memberships):
  for k,v in m.items():weighted[k]+=w*v
 plan={'schema':1,'seed':args.seed,'source_sha256':summary['train']['source_sha256'],'weights':weights,'rows':len(weights),'weight_cap':20,'raw_outcome_mass':totals,'expected_sampled_outcome_mass':dict(weighted),'policy':'equal-task/equal-outcome fractional multiplicative calibration (400 iterations), hard 20x mean cap; infeasible targets approximate'}
 (args.out/'sampling.json').write_bytes(orjson.dumps(plan,option=orjson.OPT_INDENT_2))
 valrows=sorted({x['index']:x for entries in validation.values() for x in entries}.values(),key=lambda x:x['index'])
 (args.out/'validation-selection.json').write_text(json.dumps({'source_sha256':summary['validation']['source_sha256'],'rows':valrows,'strata':validation},indent=2))
 summary.update(seed=args.seed,validation_subset_rows=len(valrows),source=str(args.source.resolve()),tokenizer_sha256=hashlib.sha256((args.base/'tokenizer.json').read_bytes()).hexdigest(),unchanged_splits=['train','validation','test'],test_opened=False,group_disjoint=True,policy=plan['policy'],limitations=['Class balance is approximate for mixed-feature rows and capped weights.','Rare checks absent from training cannot be learned by oversampling.','Regex spans cover canonical rendered facts; they are not arithmetic supervision.','Units and numbers are jointly emphasized; feature IDs remain ordinary tokens.'])
 (args.out/'manifest.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
