"""Produce a submission table from matched paragraph audit results."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('run',type=Path)
a=p.parse_args()
reports={mode:json.loads((a.run/f'{mode}-metrics/metrics.json').read_text()) for mode in ('frozen','sft')}
ids=[]
for mode in reports:
 rows=[json.loads(x) for x in (a.run/f'{mode}.jsonl').open()]
 ids.append({r['id']:(r['question'],r['answer']) for r in rows})
assert ids[0]==ids[1], 'Evaluation inputs differ'
lines=['| Task | Model | Examples | Exact text agreement | Blank | Malformed flag | Possible truncation |',
       '|---|---|---:|---:|---:|---:|---:|']
for task in ('Q1','Q2','Q3','Q4','Q6'):
 for mode,report in reports.items():
  r=report['by_group'][f'task/{task}']
  lines.append(f"| {task} | {mode} | {r['rows']} | {r['exact_text_rate']:.1%} | {r['blank']} | {r['malformed']} | {r['possible_truncation']} |")
lines+=['','Evaluation slice selected before these predictions. Exact text agreement is supplementary. Malformed and truncation flags are heuristics. Factual task scores require review of the saved structured references and predictions.']
(a.run/'comparison.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
