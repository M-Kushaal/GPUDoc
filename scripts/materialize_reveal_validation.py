"""Copy only the fixed development subset, preserving original JSONL bytes."""
import argparse,json,shutil
from pathlib import Path
from model import Examples,digest
p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('metadata',type=Path);a=p.parse_args()
selection=json.loads((a.metadata/'validation-selection.json').read_text())
assert digest(a.source/'validation.jsonl')==selection['source_sha256']
out=a.metadata/'eval';out.mkdir(exist_ok=False)
with Examples(a.source/'validation.jsonl') as rows,(a.source/'validation.jsonl').open('rb') as src,(out/'validation.jsonl').open('wb') as dst:
 for r in selection['rows']:
  src.seek(rows.offsets[r['index']]);line=src.readline();assert json.loads(line)['id']==r['id'];dst.write(line)
shutil.copyfile(a.source/'scaler.json',out/'scaler.json')
print(json.dumps({'rows':len(selection['rows']),'validation_sha256':digest(out/'validation.jsonl'),'scaler_sha256':digest(out/'scaler.json')}))
