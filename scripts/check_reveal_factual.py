"""CPU integrity, tokenizer alignment, loss/gradient and adapter reload checks.
No pretrained weights, inference, optimizer steps, or training jobs are used.
"""
import argparse
from collections import Counter
import hashlib
import json
import random
from pathlib import Path
import tempfile
from types import SimpleNamespace
import orjson
import torch
from transformers import AutoTokenizer
from reveal_factual import answer_hash, continuation_loss, outcomes, spans, token_mask, weighted_ce
from model import Examples, adapter_state, batch, enable_adapter, restore, save_state


def unit_checks(tok):
 # Hand-computed weighted CE, masked positions and gradients; no model run.
 logits=torch.tensor([[[0.,1.,2.],[2.,1.,0.],[1.,0.,2.]]],requires_grad=True)
 labels=torch.tensor([[2,0,-100]]);fact=torch.tensor([[True,False,True]])
 loss,m=weighted_ce(logits,labels,fact,3.)
 ce=torch.nn.functional.cross_entropy(logits[:,:2,:].reshape(-1,3),labels[:,:2].reshape(-1),reduction='none')
 torch.testing.assert_close(loss,(3*ce[0]+ce[1])/4)
 loss.backward();assert logits.grad[0,2].abs().sum()==0
 torch.testing.assert_close(logits.grad[0,0].abs().sum(),3*logits.grad[0,1].abs().sum())
 unit,_=weighted_ce(logits.detach(),labels,fact,1.)
 torch.testing.assert_close(unit,ce.mean());assert m['factual_tokens']==m['prose_tokens']==1
 # Protocol mock exercises continuation assembly/shift, not a language model.
 class MockLLM:
  config=SimpleNamespace(max_position_embeddings=2000)
  def get_input_embeddings(self):return lambda ids: torch.zeros((*ids.shape,2))
  def __call__(self,**kw):
   self.input=kw
   return SimpleNamespace(logits=torch.zeros((1,kw['inputs_embeds'].shape[1],len(tok))))
 class Mock:
  tokenizer=tok;llm=MockLLM()
  def pad_and_apply_batch(self,b):return torch.zeros((1,3,2)),torch.ones((1,3),dtype=torch.long)
 mock=Mock();row={'answer':'No qualifying utilization dips were observed.'}
 got,metric=continuation_loss(mock,[{}],row,3.)
 assert mock.llm.input['inputs_embeds'].shape[1]==3+len(tok.encode(row['answer'],add_special_tokens=False))+1
 assert abs(got.item()-torch.log(torch.tensor(float(len(tok)))).item())<1e-5
 # Random tiny adapter state only: no forward pass or pretrained weights.
 from transformers import LlamaConfig,LlamaForCausalLM
 class Holder(torch.nn.Module):
  def __init__(self):
   super().__init__();self.llm=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2));self.requires_grad_(False)
   self.encoder=torch.nn.Linear(2,2);self.projector=torch.nn.Linear(2,2)
 model=Holder();enable_adapter(model,dict(r=2,alpha=4,dropout=0.05))
 with torch.no_grad():
  for name,param in model.llm.named_parameters():
   if 'lora_' in name:param.fill_(0.125)
 state={'identity':{'fixture':1},'encoder':model.encoder.state_dict(),'projector':model.projector.state_dict(),**adapter_state(model)}
 with tempfile.TemporaryDirectory() as d:
  path=Path(d)/'fixture.pt';save_state(path,state);fresh=Holder();restore(fresh,path,{'fixture':1})
  for key,value in adapter_state(fresh)['lora_state'].items():torch.testing.assert_close(value,state['lora_state'][key])
  assert all(not p.requires_grad for n,p in fresh.llm.named_parameters() if 'lora_' not in n)
 return dict(loss_arithmetic_and_gradient=True,continuation_boundary_mock=True,lora_checkpoint_roundtrip=True)


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('metadata',type=Path);p.add_argument('--base',type=Path,required=True);a=p.parse_args()
 assert not torch.cuda.is_available(),'Run with CUDA_VISIBLE_DEVICES=""'
 tok=AutoTokenizer.from_pretrained(a.base,local_files_only=True,use_fast=True)
 report={};manifest=json.loads((a.metadata/'manifest.json').read_text());stats=json.loads((a.source/'scaler.json').read_text())
 plan=json.loads((a.metadata/'sampling.json').read_text());expected=Counter();combos=set();ids=set()
 source_checksums={line.split()[1].lstrip('*'):line.split()[0] for line in (a.source/'SHA256SUMS').read_text().splitlines()}
 schedules=[random.Random(manifest['seed']+epoch).choices(range(plan['rows']),weights=plan['weights'],k=1200) for epoch in range(4)]
 selected=Counter(index for order in schedules for index in order)
 pilot_counts=Counter();pilot_groups=set();pilot_runs=set();pilot_ids=[]

 for split in ('train','validation'):
  n=0;digest=hashlib.sha256();coverage=Counter();combo_seen=set()
  with (a.source/(split+'.jsonl')).open('rb') as rows,(a.metadata/(split+'-annotations.jsonl')).open('rb') as annotations:
   for index,line in enumerate(rows):
    digest.update(line);r=orjson.loads(line);ann=orjson.loads(next(annotations))
    assert ann['index']==index and ann['id']==r['id'] and ann['answer_sha256']==answer_hash(r['answer'])
    assert r['id'] not in ids;ids.add(r['id'])
    assert ann['spans']==spans(r['answer']) and ann['outcomes']==outcomes(r)
    tid,mask=token_mask(tok,r['answer'],ann['spans']);assert ann['tokens']==len(tid)+1 and ann['factual_tokens']==sum(mask)
    # Every rendered quantity must be marked, independently of the span regex.
    import re
    for m in re.finditer(r'(?<!\w)\d+(?:\.\d+)?',r['answer']):
     if r['answer'][max(0,m.start()-4):m.start()].lower().endswith('gpu '):continue
     assert any(s['start']<=m.start() and s['end']>=m.end() for s in ann['spans']),(r['id'],m.group())
    combo=(r['task'],r['feature_count'],len(r['channels']))
    if combo not in combo_seen:
     combo_seen.add(combo);prepared=batch(r,stats)
     assert 'answer' not in prepared[0] and prepared[0]['post_prompt']==r['question']
     assert prepared[0]['time_series'].shape==(len(r['channels']),r['window_length'])
     assert torch.isfinite(prepared[0]['time_series']).all()
     # Verify continuation tokens fit with the unchanged prompt segment policy.
     b=prepared[0];prompt_tokens=sum(len(tok.encode(x)) for x in [b['pre_prompt'],*b['time_series_text'],b['post_prompt']])+len(r['channels'])*(r['window_length']//4)
     assert prompt_tokens+len(tid)+1<json.loads((a.base/'config.json').read_text())['max_position_embeddings']
    coverage.update(s['kind'] for s in ann['spans'])
    if split=='train':
     if index in selected:
      pilot_groups.add(r['group']);pilot_runs.add(r['run']);pilot_ids.append(r['id'])
      pilot_counts[r['task']+'/'+str(r['feature_count'])]+=selected[index]
     w=plan['weights'][index]
     assert w>0 and torch.isfinite(torch.tensor(w))
     for k,v in ann['outcomes'].items():expected[k]+=w*v
    n+=1
    if n%20000==0:print('verify',split,n,flush=True)
   assert not annotations.readline()
  assert digest.hexdigest()==manifest[split]['source_sha256']==source_checksums[split+'.jsonl']
  report[split]={'verified_rows':n,'batch_combinations':len(combo_seen),'span_counts':dict(coverage)}
 assert all(abs(expected[k]-v)<1e-6 for k,v in plan['expected_sampled_outcome_mass'].items())
 assert abs(sum(plan['weights'])/len(plan['weights'])-1)<1e-10
 selection=json.loads((a.metadata/'validation-selection.json').read_text())
 with Examples(a.source/'validation.jsonl') as val:
  for r in selection['rows']:assert val[r['index']]['id']==r['id']
  if (a.metadata/'eval/validation.jsonl').exists():
   with (a.metadata/'eval/validation.jsonl').open('rb') as subset,(a.source/'validation.jsonl').open('rb') as original:
    for r in selection['rows']:
     original.seek(val.offsets[r['index']]);assert original.readline()==subset.readline()
    assert not subset.readline()
   assert (a.metadata/'eval/scaler.json').read_bytes()==(a.source/'scaler.json').read_bytes()
 sampling_report=dict(epoch_samples=1200,epochs=4,seed=manifest['seed'],unique_rows=len(selected),draws=sum(selected.values()),max_row_repeats=max(selected.values()),groups=sorted(pilot_groups),recordings=len(pilot_runs),task_feature_draw_counts=dict(pilot_counts),index_schedule_sha256=hashlib.sha256(json.dumps(schedules).encode()).hexdigest(),note='Both pilot arms use these identical deterministic sample indices; the same waveform can be resampled within and across epochs.')
 (a.metadata/'pilot-sampling-report.json').write_text(json.dumps(sampling_report,indent=2))
 report.update(unit_checks(tok))
 report.update(passed=True,cuda_used=False,pretrained_weights_loaded=False,inference_or_training_run=False,loss_arithmetic_and_gradient=True,continuation_boundary_mock=True,lora_checkpoint_roundtrip=True,validation_subset_rows=len(selection['rows']),test_opened=False)
 (a.metadata/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
