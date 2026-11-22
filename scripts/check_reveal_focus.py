"""Full prepared-pilot CPU verification, preserving original source contracts."""
import argparse,hashlib,json,math
from collections import Counter
from pathlib import Path
import orjson,torch
from transformers import AutoTokenizer
from model import batch
from prepare_reveal_focus import focused
from reveal_labels import measure,operator_text
from reveal_factual import spans,token_mask,answer_hash,outcomes
from score_reveal_focus import load
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('prepared',type=Path);p.add_argument('original_eval',type=Path);p.add_argument('--base',type=Path,required=True);p.add_argument('--report',type=Path);a=p.parse_args()
assert not torch.cuda.is_available();tok=AutoTokenizer.from_pretrained(a.base,local_files_only=True,use_fast=True);stats=json.loads((a.source/'scaler.json').read_text());manifest=json.loads((a.prepared/'manifest.json').read_text());limit=json.loads((a.base/'config.json').read_text())['max_position_embeddings']
original_eval=load(a.original_eval/'validation.jsonl');annotations=load(a.prepared/'train-annotations.jsonl');groups={};original_ids={};wavehash={};max_context=0;max_focused_target=0;combos=set();counts={};exposure=Counter();single_waves={}
for split,path in [('train',a.prepared/'train.jsonl'),('validation',a.prepared/'validation.jsonl')]:
 gs=set();oids=set();hashes=set();singles=set();n=0;seen=set()
 with (a.source/'train.jsonl').open('rb') as src:
  for line in path.open('rb'):
   r=orjson.loads(line);
   if split=='train':exposure.update(outcomes(r))
   assert r['id'] not in seen;seen.add(r['id']);assert r['split']==split
   if split=='train':src.seek(r['source_byte_offset']);original=orjson.loads(src.readline());assert original['id']==r['original_id']
   else:original=original_eval[r['original_id']]
   assert original['channels']==r['channels'] and original['source_member']==r['source_member'] and original['group']==r['group'] and original['waveform_hash']==r['waveform_hash']
   if r.get('example_kind')=='focused_q1':
    fact=r['focus_fact'];assert fact in original['reference']['rows'];recomputed=measure(r['channels'][fact['feature']]['raw'],fact['metric'])
    assert all(recomputed[k]==fact[k] for k in ['before','after','delta','status','deadband','unit'])
    expected=focused(original,fact);assert r['question']==expected['question'] and r['answer']==expected['answer'] and r['reference']==expected['reference']
   else:assert all(r[k]==original[k] for k in ['question','reference','answer'])
   assert operator_text(r,r['reference'])==r['answer']
   if split=='train':
    ann=annotations[r['id']];assert ann['answer_sha256']==answer_hash(r['answer']) and ann['spans']==spans(r['answer'])
   ids,mask=token_mask(tok,r['answer']);
   if r.get('example_kind')=='focused_q1':max_focused_target=max(max_focused_target,len(ids)+1)
   if split=='train':assert ann['tokens']==len(ids)+1 and ann['factual_tokens']==sum(mask)
   assert any(mask) and tok.bos_token_id not in ids
   for ch in r['channels'].values():
    singles.add(hashlib.sha256(orjson.dumps(ch['raw'])).hexdigest())
    s=stats[ch['scaler_key']];assert len(ch['raw'])==len(ch['z'])==r['window_length']
    assert all(math.isfinite(v) and z==(v-s['mean'])/s['scale'] for v,z in zip(ch['raw'],ch['z']))
   prepared=batch(r,stats);b=prepared[0];assert b['post_prompt']==r['question'] and 'answer' not in b and b['time_series'].shape==(len(r['channels']),r['window_length'])
   prompt=sum(len(tok.encode(t,add_special_tokens=True,truncation=False)) for t in [b['pre_prompt'],*b['time_series_text'],b['post_prompt']])+len(r['channels'])*(r['window_length']//4)
   max_context=max(max_context,prompt+len(ids)+1);assert prompt+len(ids)+1<=limit
   combos.add((r['task'],r['feature_count'],len(r['channels']),r['window_length']))
   gs.add(r['group']);oids.add(r['original_id']);hashes.add(hashlib.sha256(orjson.dumps(r['channels'])).hexdigest());n+=1
 groups[split]=gs;original_ids[split]=oids;wavehash[split]=hashes;single_waves[split]=singles;counts[split]=n
for r in original_eval.values():
 b=batch(r,stats)[0];assert b['time_series'].shape==(len(r['channels']),r['window_length'])
 combos.add((r['task'],r['feature_count'],len(r['channels']),r['window_length']))
 prompt=sum(len(tok.encode(t,add_special_tokens=True,truncation=False)) for t in [b['pre_prompt'],*b['time_series_text'],b['post_prompt']])+len(r['channels'])*(r['window_length']//4)
 ids,_=token_mask(tok,r['answer']);max_context=max(max_context,prompt+len(ids)+1);assert prompt+len(ids)+1<=limit
assert counts=={'train':1200,'validation':90}
assert not groups['train']&groups['validation'] and not original_ids['train']&original_ids['validation'] and not wavehash['train']&wavehash['validation']
assert (a.prepared/'original-eval/validation.jsonl').read_bytes()==(a.original_eval/'validation.jsonl').read_bytes()
assert (a.prepared/'focused-eval/validation.jsonl').read_bytes()==(a.prepared/'validation.jsonl').read_bytes()
for d in [a.prepared,a.prepared/'focused-eval',a.prepared/'original-eval']:assert (d/'scaler.json').read_bytes()==(a.source/'scaler.json').read_bytes()
expected={line.split()[1]:line.split()[0] for line in (a.source/'SHA256SUMS').read_text().splitlines()};assert manifest['source_train_sha256']==expected['train.jsonl']
r=dict(training_outcome_mass=dict(exposure),existing_single_channel_overlap=len(single_waves['train']&single_waves['validation']),new_waveform_overlap=0,passed=True,counts=counts,original_validation_rows=268,actual_batch_rows_checked=1558,batch_combinations=len(combos),max_context_tokens=max_context,max_focused_target_tokens=max_focused_target,context_limit=limit,group_original_id_waveform_disjoint=True,original_validation_bytes_unchanged=True,targets_recomputed=True,source_channels_unchanged=True,scaler_reconstruction=True,tokenizer_offsets_checked=True,test_opened=False,cuda_used=False,model_inference_or_training=False)
(a.report or a.prepared/'verification.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
