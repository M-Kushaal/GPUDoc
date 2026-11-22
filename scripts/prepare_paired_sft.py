"""Prepare real and counterfactual waveform questions for the paired pilot."""
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import orjson
from reveal_labels import METRICS, dips, feature_name, measure, operator_text
from score_reveal_focus import assess

root = Path(sys.argv[1])
source = Path('/mnt/shared/datasets/reveal-sft-waveform-only-v1')
prior = Path('/mnt/shared/datasets/reveal-focused-sentence-v1')
stats = json.loads((source/'scaler.json').read_text())
rng = random.Random(1733)
splits = ['train', 'real', 'edited', 'regression']
files = {}
for name in splits:
    folder = root/name
    folder.mkdir()
    shutil.copyfile(source/'scaler.json', folder/'scaler.json')
    files[name] = (folder/('train.jsonl' if name=='train' else 'validation.jsonl')).open('wb')
seen = defaultdict(set)
groups = defaultdict(set)
runs = defaultdict(set)
counts = Counter()


def emit(split, row):
    assert row['id'] not in seen[split]
    seen[split].add(row['id'])
    groups[split].add(row['group'])
    runs[split].add((row['group'], row['run']))
    counts[split+'/'+row['task']] += 1
    files[split].write(orjson.dumps(row)+b'\n')


def changed(row, feature, values):
    c = row['channels'][feature]
    scaler = stats[c['scaler_key']]
    z = [(v-scaler['mean'])/scaler['scale'] for v in values]
    channels = dict(row['channels'])
    channels[feature] = dict(c, raw=values, z=z)
    return dict(row, channels=channels, source_waveform_hash=row.get('waveform_hash'),
                waveform_hash=hashlib.sha256(orjson.dumps([c['raw'] for c in channels.values()])).hexdigest())


def question(row, key, suffix):
    c = row['channels'][key]
    f = dict(measure(c['raw'], c['metric']), feature=key, metric=c['metric'])
    name = feature_name(f)
    unit = METRICS[c['metric']][1].replace('degC','°C')
    # Whole physical units for display. Preserve the unrounded threshold decision.
    rounded = dict(f, before=float(round(f['before'])), after=float(round(f['after'])))
    verb = {'up':'rose','down':'fell','stable':'stayed roughly steady'}[f['status']]
    q = f"Compare the first-half and second-half medians of {name}. At or below {f['deadband']} {f['unit']} of absolute change, report stable. Give direction and both readings rounded to the nearest whole {unit}."
    a = f"{name} {verb} from {rounded['before']:.0f} {unit} to {rounded['after']:.0f} {unit}."
    assert assess(a,rounded)['complete_fact_correct']
    return dict(row,id=row['id']+'/'+key+'/'+suffix,question=q,answer=a,focus_fact=rounded,
                original_fact=f,reference={'rows':[f]},example_kind=suffix)


def variant(row,key,kind):
    target = key if kind!='distractor' else rng.choice([k for k in row['channels'] if k!=key])
    c=row['channels'][target]
    v=c['raw']
    h=len(v)//2
    f=measure(v,c['metric'])
    band=f['deadband']
    upper=100 if METRICS[c['metric']][1]=='%' else max(max(v),f['before']+2*band)
    for sign in rng.sample([-1,1],2):
        desired=f['before']+sign*band*rng.uniform(1.15,2.2)
        shift=desired-f['after']
        vals=v[:-h]+[min(upper,max(0,x+shift)) for x in v[-h:]]
        g=measure(vals,c['metric'])
        if g['after']==f['after']:continue
        if kind=='flip' and g['status']==f['status']:continue
        if kind=='same' and g['status']!=f['status']:continue
        return changed(row,target,vals)


def event_row(row,suffix):
    key=next(k for k,c in row['channels'].items() if c['metric']=='gpu_util')
    f=dict(dips(row['channels'][key]['raw'],row['cadence_s']),eligible=True,feature=key,metric='gpu_util')
    ref={'rows':[f]}
    q='Using the first 10 samples as baseline, report GPU 0 utilization drops of at least 20 percentage points lasting five or more samples. Give onset, duration and recurrence in seconds.'
    assert key=='gpu0_gpu_util'
    code = 'EVENTS' if f['events'] else 'NO_QUALIFYING_EVENTS'
    return dict(row,id=row['id']+'/'+suffix,task='Q2',reference=ref,question=q,answer_code=code,answer=operator_text(dict(row,task='Q2',answer_code=code),ref))


# Choose original rows via deterministic reservoirs of file offsets.
def select(split, cap):
    pool=defaultdict(list); n=Counter()
    with (source/(split+'.jsonl')).open('rb') as stream:
        while True:
            pos=stream.tell();line=stream.readline()
            if not line:break
            row=orjson.loads(line)
            if row['id'] in excluded or (split=='validation' and row['waveform_hash'] in excluded_hash):continue
            if row['task']=='Q1':
                fact=rng.choice(row['reference']['rows'])
                if 'before' not in fact:continue
                cls=fact['status']; key=fact['feature']
            else:
                if split=='train':continue
                cls=row['task'];key=None
            n[cls]+=1
            item=(pos,key)
            if len(pool[cls])<cap:pool[cls].append(item)
            else:
                j=rng.randrange(n[cls])
                if j<cap:pool[cls][j]=item
        for cls,items in sorted(pool.items()):
            recordings=set()
            for pos,key in items:
                stream.seek(pos);row=orjson.loads(stream.readline())
                ident=(row['group'],row['run'])
                if split=='validation' and ident in recordings:continue
                recordings.add(ident)
                yield cls,row,key
                if split=='validation' and len(recordings)>=30:break


excluded=set();excluded_hash=set()
for path in [prior/'original-eval/validation.jsonl',Path('/mnt/shared/gpudoc/runs/full-waveform-sft-7qAJz5/eval-data/validation.jsonl')]:
    for line in path.open('rb'):
        row=orjson.loads(line);excluded.add(row['id']);excluded_hash.add(row['waveform_hash'])
for line in (prior/'train.jsonl').open('rb'):
    row=orjson.loads(line)
    if row['example_kind']=='original_paragraph':emit('train',row)
for split,cap in [('train',650),('validation',750)]:
    for cls,row,key in select(split,cap):
        if key is None:
            emit('regression',row);continue
        dst='train' if split=='train' else 'real'
        base=question(row,key,'original')
        emit(dst,base)
        kind=rng.choice(['flip','same','distractor'])
        edit=variant(row,key,kind)
        if edit:
            alt=question(edit,key,kind)
            assert alt['question']==base['question']
            if kind=='distractor':assert alt['answer']==base['answer']
            if split=='validation':emit('edited',base)
            emit('train' if split=='train' else 'edited',alt)
            counts['edit/'+split+'/'+kind]+=1

duration=next(Path('.').glob('q2-duration*/reveal-q2-duration'))
for line in (duration/'train.jsonl').open('rb'):
    row=orjson.loads(line)
    assert row['split']=='train'
    base=event_row(row,'duration')
    assert base['reference']['rows'][0]['events']==row['reference']['events']
    emit('train',base)
    k='gpu0_gpu_util';v=row['channels'][k]['raw'];events=row['reference']['events']
    if len(events)==1:
        event=events[0];a,b=event['start'],event['end']
        if 10<a<b<len(v)-8 and b-a<=25 and all(median(v[:10])-x<20 for x in v[b:b+8]):
            vals=v.copy();vals[a:b+8]=v[b:b+8]+v[a:b]
            alt=event_row(changed(row,k,vals),'shift8')
            ev=alt['reference']['rows'][0]['events']
            if len(ev)==1 and ev[0]['start']==a+8 and ev[0]['end']==b+8:emit('train',alt)
for f in files.values():f.close()
assert not groups['train'] & (groups['real']|groups['regression'])
assert not runs['train'] & (runs['real']|runs['regression'])
assert counts['real/Q1']>=60 and counts['edited/Q1']>0
shutil.copyfile(root/'real/validation.jsonl',root/'train/validation.jsonl')
(root/'manifest.json').write_text(json.dumps(dict(counts=counts,recordings={s:len(v) for s,v in runs.items()},seed=1733),indent=2))
print((root/'manifest.json').read_text())
