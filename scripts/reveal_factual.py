"""Training-only factual spans, deterministic sampling and continuation-token loss.

No computed facts are appended to model inputs. Character spans reference the
unchanged deterministic answer. Number matching explicitly excludes GPU IDs.
"""
import hashlib
import json
import math
import random
import re
from collections import Counter

# Spans are conservative: unrecognized text remains prose, never guessed facts.
PATTERNS = {
 'number_unit': r'(?<![\w.])[+-]?\d+(?:\.\d+)?\s*(?:percentage points|degC|°C|MHz|MiB|pp|W|%|s)\b|(?<![\w.])[+-]?\d+(?:\.\d+)?%',
 'direction': r'\b(?:rose|fell|an increase|a decrease|stayed roughly steady|stayed within the stability threshold|largest change|largest changes|tied between|showed no sustained change)\b',
 'dip_decision': r'\b(?:No qualifying utilization dips were observed|dipped at|was already low at|stayed low for(?: at least)?|Multiple dips were observed|No repeat dip was observed|insufficient readings|insufficient evidence)\b',
 'recommendation': r'\b(?:Check thermal throttle indicators, cooling, and clock policy|Check batch delivery and step timing|Check requested clocks, power caps, and throttle reasons|Check allocation history and memory pressure|Check per-device workload placement and synchronization|I don\'t have enough evidence to recommend a specific check)\b',
}
REGEX = {k: re.compile(v, re.I) for k,v in PATTERNS.items()}


def answer_hash(text):
 return hashlib.sha256(text.encode()).hexdigest()


def spans(text):
 return sorted([{'start':m.start(),'end':m.end(),'kind':k,'text':m.group()} for k,p in REGEX.items() for m in p.finditer(text)],key=lambda s:(s['start'],s['end'],s['kind']))


def token_mask(tokenizer, answer, annotations=None):
 annotations = spans(answer) if annotations is None else annotations
 encoded=tokenizer(answer,add_special_tokens=False,return_offsets_mapping=True,truncation=False)
 mask=[any(b>a and a<s['end'] and b>s['start'] for s in annotations) for a,b in encoded['offset_mapping']]
 return encoded['input_ids'],mask


def outcomes(row):
 """Fractional feature memberships avoid making mixed windows one label."""
 t=row['task'];ref=row['reference']; c=Counter()
 if t=='Q6': c[ref['preferred'] or 'abstain']=1
 elif t=='Q2':
  facts=[f for f in ref['rows'] if f.get('eligible',False)]
  if any(f.get('events') for f in facts): c['dip']=1
  elif any(not f.get('complete',False) for f in facts): c['insufficient']=1
  else:
   from statistics import median
   near=False
   for f in facts:
    vals=row['channels'][f['feature']]['raw'];base=median(vals[:10]);run=0
    for v in vals[10:]:
     run=run+1 if base-v>=20 else 0
     if 1<=run<=4:near=True
    # Sustained near-threshold drops, 15 <= depth <20, are also difficult negatives.
    run=0
    for v in vals[10:]:
     run=run+1 if base-v>=15 else 0
     if run>=5:near=True
   c['near_miss' if near else 'quiet']=1
 else:
  for f in ref['rows']:
   label=f['status']
   if t=='Q4' and label=='changed':label=f['direction']
   c[label]+=1
 if not c:raise ValueError('No outcome membership: '+row['id'])
 n=sum(c.values());return {t+'/'+k:v/n for k,v in c.items()}


def sampling_weights(memberships, cap=20.):
 """Calibrate mixed-row exposure by multiplicative fractional updates."""
 import numpy as np
 totals=Counter()
 for m in memberships:totals.update(m)
 keys=sorted(totals);ki={k:i for i,k in enumerate(keys)};n=len(memberships)
 rows=[];cols=[];values=[]
 for i,m in enumerate(memberships):
  for k,v in m.items():rows.append(i);cols.append(ki[k]);values.append(v)
 rows=np.asarray(rows);cols=np.asarray(cols);values=np.asarray(values)
 ntask=Counter(k.split('/')[0] for k in keys)
 target=np.array([n/(len(ntask)*ntask[k.split('/')[0]]) for k in keys])
 w=np.ones(n)
 for _ in range(400):
  mass=np.bincount(cols,weights=w[rows]*values,minlength=len(keys))
  gradient=np.bincount(rows,weights=values*np.log(target/np.maximum(mass,1e-12))[cols],minlength=n)
  w=np.clip(w*np.exp(.75*gradient),1e-6,cap)
  w/=w.mean()
 # Project the final mean to exactly one while respecting the hard repeat cap.
 lo,hi=0.,1e6
 for _ in range(64):
  mid=(lo+hi)/2
  if np.clip(w*mid,1e-6,cap).sum()>n:hi=mid
  else:lo=mid
 w=np.clip(w*((lo+hi)/2),1e-6,cap)
 return w.tolist(),dict(totals)


def epoch_order(weights, seed, epoch):
 return random.Random(seed+epoch).choices(range(len(weights)),weights=weights,k=len(weights))


def weighted_ce(logits, labels, factual, weight=3.):
 """Logits/labels already causally aligned; pads/prompts use label=-100."""
 import torch
 import torch.nn.functional as F
 losses=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),labels.reshape(-1),reduction='none',ignore_index=-100).reshape(labels.shape)
 valid=labels.ne(-100);fact=factual.bool() & valid;prose=valid & ~fact
 weights=torch.where(fact,weight,1.).to(losses.dtype)*valid
 result=(losses*weights).sum()/weights.sum().clamp_min(1)
 metrics={ 'factual_loss_sum':losses[fact].detach().sum().item(),'factual_tokens':fact.sum().item(),
           'prose_loss_sum':losses[prose].detach().sum().item(),'prose_tokens':prose.sum().item() }
 return result,metrics


def continuation_loss(model, prepared, row, factual_weight=1., annotation=None):
 """One row, matching generate() prompt boundary. No answer BOS, explicit EOS."""
 import torch
 if len(prepared)!=1:raise ValueError('Continuation loss requires single-row microbatch')
 if annotation is not None and annotation['answer_sha256']!=answer_hash(row['answer']):raise ValueError('Stale annotation')
 ids,mask=token_mask(model.tokenizer,row['answer'],None if annotation is None else annotation['spans'])
 ids=ids+[model.tokenizer.eos_token_id];mask=mask+[False]
 prompt,attention=model.pad_and_apply_batch(prepared)
 device=prompt.device;target=torch.tensor([ids],device=device)
 embeds=model.llm.get_input_embeddings()(target)
 combined=torch.cat((prompt,embeds),dim=1)
 max_context=model.llm.config.max_position_embeddings
 if combined.shape[1]>max_context:raise ValueError('Context overflow; truncation forbidden')
 attn=torch.cat((attention,torch.ones_like(target)),dim=1)
 outputs=model.llm(inputs_embeds=combined,attention_mask=attn,use_cache=False,return_dict=True)
 # Last prompt position predicts first answer token; final answer position predicts nothing.
 aligned=outputs.logits[:,prompt.shape[1]-1:-1,:]
 return weighted_ce(aligned,target,torch.tensor([mask],device=device),factual_weight)
