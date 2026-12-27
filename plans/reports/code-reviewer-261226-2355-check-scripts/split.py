import sys, json, collections, numpy as np
sys.path.insert(0,'.')
from pathlib import Path
from fracture_baseline_lib.caption_table_and_split import *
D=Path('data')
pc=load_reference_captions(D); pm=load_paper_model_captions(D)
print(len(pc),len(pm), sum(p in pc for p in pm), collections.Counter(len(v['captions']) for v in pc.values()))
allobj=collections.Counter(map(base_object,pc)); sobj=collections.Counter(map(base_object,pm))
print('objects all',len(allobj),'scored',len(sobj))
fr=np.array([sobj[o]/allobj[o] for o in allobj]); print('per-object scored fraction quantiles',np.quantile(fr,[0,.1,.5,.9,1]).round(3),'mean',fr.mean().round(3),'objects with 0:',(fr==0).sum())
# expected under by-piece random
exp_var=np.mean([0.1*0.9/allobj[o] for o in allobj]); print('var obs',fr.var(),'binomial',exp_var)
ff=lambda p:(base_object(p),p.split('/')[4])
tr=set(ff(p) for p in pc if p not in pm); print('scored whose sibling fracture-event pieces in train',np.mean([ff(p) in tr for p in pm]))
import csv
r=list(csv.DictReader(open(D/'reviewer-scores.csv',encoding='utf-8-sig')))
print(len(r), collections.Counter(x['reviewer'] for x in r).most_common(5), r[0]['scored_at'], max(x['scored_at'] for x in r))
s=collections.defaultdict(list)
for x in r:
  for k in (1,2):
    if x[f'score_{k}']: s[k].append(float(x[f'score_{k}']))
print({k:(len(v),np.mean(v)) for k,v in s.items()})
# predictions consistent across rows
d=collections.defaultdict(set)
for x in r: d[x['path'].strip()].add((x['pred_caption_1'],x['pred_caption_2']))
print('paths with differing preds',sum(len(v)>1 for v in d.values()))
# exact matches paper preds vs own refs / other refs
allrefs=set(c for p,v in pc.items() if p not in pm for c in v['captions'])
own=np.mean([pm[p][0] in pc[p]['captions'] for p in pm]); other=np.mean([pm[p][0] in allrefs for p in pm])
print('pred == own ref',own,'pred == some train ref',other)
print('test class dist',collections.Counter(pc[p]['class'] for p in pm).most_common())
