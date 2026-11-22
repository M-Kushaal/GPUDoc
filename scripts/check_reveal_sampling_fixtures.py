"""CPU fixtures for quiet, 4/5-sample and near-threshold sampling classes."""
import json
from reveal_factual import outcomes
from reveal_labels import dips
checks={}
for name,depth,duration,expected in [('quiet',0,0,'quiet'),('four_samples',20,4,'near_miss'),('five_samples',20,5,'dip'),('near_threshold',19,6,'near_miss')]:
 raw=[100.]*64
 raw[30:30+duration]=[100.-depth]*duration
 fact=dict(dips(raw,.1),feature='gpu0_gpu_util',eligible=True)
 row={'id':name,'task':'Q2','reference':{'rows':[fact,{'eligible':False,'feature':'gpu0_gpu_power'}]},'channels':{'gpu0_gpu_util':{'raw':raw}}}
 got=outcomes(row);assert got=={'Q2/'+expected:1.},got;checks[name]=got
print(json.dumps({'passed':True,'cases':checks},indent=2))
