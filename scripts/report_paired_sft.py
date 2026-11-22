"""Summarize factual metrics for the same paired pilot validation windows."""
import json, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from score_reveal_focus import READINGS, load

root=Path(sys.argv[1])
report={}
for mode in ('candidate','epoch1','epoch2'):
    path=root/mode
    stats={}
    for split in ('real','edited'):
        details=load(path/(split+'-scores')/'assessments.jsonl')
        refs=load(root/split/'validation.jsonl')
        errors=defaultdict(list)
        pairs=defaultdict(list)
        for key,row in details.items():
            a=row['assessment']
            source=refs[key]
            pairs[key.rsplit('/',1)[0]].append(a)
            reads=[m for clause in a['clauses'] for m in READINGS.finditer(clause)]
            if a['unit']=='correct' and len(reads)==1:
                before,_,after,unit=reads[0].groups()
                if after is not None and unit:
                    for field,value in [('before',before),('after',after)]:
                        errors[source['original_fact']['metric']+'/'+field].append(abs(float(value)-source['original_fact'][field]))
        summary=json.loads((path/(split+'-scores')/'metrics.json').read_text())
        stats[split]={'overall':summary['overall'],'by_direction':summary['by_true_direction'],
                      'reading_MAE_with_parse_count':{k:[mean(v),len(v)] for k,v in errors.items()}}
        if split=='edited':
            assert all(len(v)==2 for v in pairs.values())
            stats[split]['both_directions_correct']=sum(all(a['direction_correct'] for a in v) for v in pairs.values())
            stats[split]['both_facts_correct']=sum(all(a['complete_fact_correct'] for a in v) for v in pairs.values())
            stats[split]['pairs']=len(pairs)
    for split in ('regression','original'):
        stats[split]=json.loads((path/(split+'-scores')/'metrics.json').read_text())['counts']
    report[mode]=stats
(root/'comparison.json').write_text(json.dumps(report,indent=2))
for mode,s in report.items():
    print(mode,'real complete/direction',s['real']['overall']['complete_fact_correct'],s['real']['overall']['correct'],'paired complete',s['edited']['both_facts_correct'],'original Q6',s['original']['Q6']['acceptable'])
