"""CPU scorer and warm-start fixtures; no pretrained model forward/training."""
import json,tempfile
from pathlib import Path
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from model import enable_adapter,adapter_state,save_state,warm_start
from score_reveal_focus import assess

fact=dict(feature='gpu0_gpu_power',metric='gpu_power',before=40.,after=50.,status='up',unit='W',deadband=5)
cases={
 'correct':('GPU 0 power draw rose from 40 W to 50 W.',True,'correct','correct','correct'),
 'invented':('GPU 0 power draw rose from 80 W to 95 W.',False,'correct','wrong','wrong'),
 'swapped':('GPU 0 power draw rose from 50 W to 40 W.',False,'correct','wrong','wrong'),
 'wrong_gpu':('GPU 1 power draw rose from 40 W to 50 W.',False,'wrong_gpu','absent','absent'),
 'wrong_feature':('GPU 0 temperature rose from 40 °C to 50 °C.',False,'wrong_feature','absent','absent'),
 'wrong_unit':('GPU 0 power draw rose from 40 MHz to 50 MHz.',False,'correct','correct','correct'),
 'clipped':('GPU 0 power draw rose from 40 W to',False,'correct','correct','absent'),
 'conflict':('GPU 0 power draw rose from 40 W to 50 W but fell.',False,'ambiguous_or_conflicting','correct','correct'),
 'duplicate_conflict':('GPU 0 power draw rose from 40 W to 50 W. GPU 0 power draw fell.',False,'ambiguous_or_conflicting','correct','correct'),
 'pronoun_conflict':('GPU 0 power draw rose from 40 W to 50 W. It fell.',False,'ambiguous_or_conflicting','correct','correct'),
 'blank':('',False,'blank','absent','absent')}
results={}
for name,(text,complete,category,before,after) in cases.items():
 a=assess(text,fact);assert (a['complete_fact_correct'],a['category'],a['before'],a['after'])==(complete,category,before,after),(name,a);results[name]=a
assert results['wrong_unit']['unit']=='wrong'
class Holder(torch.nn.Module):
 def __init__(self):
  super().__init__();self.llm=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2));self.requires_grad_(False);self.encoder=torch.nn.Linear(2,2);self.projector=torch.nn.Linear(2,2)
a=Holder();enable_adapter(a,dict(r=8,alpha=16,dropout=.05))
with torch.no_grad():
 for n,p in a.llm.named_parameters():
  if 'lora_' in n:p.fill_(.125)
state=dict(identity={'fixture':1},encoder=a.encoder.state_dict(),projector=a.projector.state_dict(),optimizer={'deliberately_not_restored':999},epoch=99,best=-100,**adapter_state(a))
with tempfile.TemporaryDirectory() as d:
 path=Path(d)/'candidate.pt';save_state(path,state);before_bytes=path.read_bytes();b=Holder();receipt=warm_start(b,path,{'fixture':1})
 assert receipt['initial_epoch']==0 and receipt['initial_best'] is None and 'optimizer' not in receipt
 assert path.read_bytes()==before_bytes
 optimizer=torch.optim.AdamW([p for p in b.parameters() if p.requires_grad]);assert len(optimizer.state)==0
 for name,v in adapter_state(b)['lora_state'].items():torch.testing.assert_close(v,state['lora_state'][name])
 for name,v in b.encoder.state_dict().items():torch.testing.assert_close(v,state['encoder'][name])
 for name,v in b.projector.state_dict().items():torch.testing.assert_close(v,state['projector'][name])
 b.encoder.requires_grad_(True);b.projector.requires_grad_(True)
 assert all(p.requires_grad for p in b.encoder.parameters()) and all(p.requires_grad for p in b.projector.parameters())
 assert all(p.requires_grad==('lora_' in n) for n,p in b.llm.named_parameters())
print(json.dumps({'passed':True,'scorer_fixtures':results,'warm_start_receipt':receipt,'original_checkpoint_read_only':True,'pretrained_weights_loaded':False,'model_forward_or_training':False},indent=2))
