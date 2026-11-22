"""Copy unchanged upstream batching utilities into a minimal CPU namespace.

Upstream package __init__ eagerly imports model and Flamingo dependencies.
This isolates only model_config.py and time_series_datasets/util.py for batch
checks without importing models or loading weights. H100 uses full upstream.
"""
import argparse,hashlib,json,shutil
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('upstream',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False);report={}
for relative in ['opentslm/model_config.py','opentslm/time_series_datasets/util.py']:
 src=a.upstream/'src'/relative;dst=a.out/relative;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst);report[relative]=hashlib.sha256(dst.read_bytes()).hexdigest()
print(json.dumps(report,indent=2))
