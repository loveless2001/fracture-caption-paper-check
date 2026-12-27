import sys, json, collections, numpy as np, pandas as pd
sys.path.insert(0,'scratch/paper')
sys.path.insert(1,'.')
import eval_captions as P
from fracture_baseline_lib.caption_table_and_split import *
from pathlib import Path
R=json.load(open('results/baseline-against-paper-model.json'))
paths=R['scores']['paths']; refs=[R['references'][p] for p in paths]; S=R['caption_sets']
pc=load_reference_captions(Path('data'))
pm=load_paper_model_captions(Path('data'))
assert all(pc[p]['captions']==R['references'][p] for p in paths); assert all(S['paper_model'][p]==pm[p][0] for p in paths)
C=P.CiderR(refs,4,6.0)
def sc(d,c=C): return np.array([c.score(d[p],r) for p,r in zip(paths,refs)])
V={n:sc(S[n]) for n in S}
for n,v in V.items(): print(f'{n:28s} {v.mean():.4f}  stored {R["scores"]["sets"][n]["cider_r"]}  maxdiff {np.abs(v-np.array(R["scores"]["per_piece"][n]["cider_r"])).max():.5f}')
obj=np.array([base_object(p) for p in paths]); cls=np.array([pc[p]['class'] for p in paths])
def boot(d,groups=None,B=5000):
    rng=np.random.default_rng(1)
    if groups is None: m=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(B)]
    else:
        u,inv=np.unique(groups,return_inverse=True); s=np.bincount(inv,d); n=np.bincount(inv)
        i=rng.integers(0,len(u),(B,len(u))); m=s[i].sum(1)/n[i].sum(1)
    return round(float(d.mean()),4), np.percentile(m,[2.5,97.5]).round(4).tolist()
for n in ['true_class','network_class','network_nearest_piece']:
    d=V[n]-V['paper_model']; print(n,'iid',boot(d),'object-cluster',boot(d,obj))
    print('   macro-class diff',np.mean([d[cls==c].mean() for c in sorted(set(cls))]).round(4), {c:round(float(d[cls==c].mean()),3) for c in sorted(set(cls))})
# doc freq from training references instead
tr=sorted(p for p in pc if p not in pm)
for name,corp in [('df=train refs',[pc[p]['captions'] for p in tr]),('df=all refs',[pc[p]['captions'] for p in pc])]:
    c=P.CiderR(corp,4,6.0); print(name,{n:round(float(sc(S[n],c).mean()),4) for n in ['paper_model','true_class','network_class','network_nearest_piece','same_caption_for_all']})
# random (not typical) training caption of the true class / same object
rng=np.random.default_rng(0)
by=collections.defaultdict(list); byo=collections.defaultdict(list)
for p in tr: by[pc[p]['class']]+=pc[p]['captions']; byo[base_object(p)]+=pc[p]['captions']
rc=[];ro=[];sets=[]
for k in range(3):
    a={p:by[pc[p]['class']][rng.integers(len(by[pc[p]['class']]))] for p in paths}; rc.append(sc(a).mean()); sets.append(a)
    b={p:(lambda l:l[rng.integers(len(l))])(byo[base_object(p)]) for p in paths}; ro.append(sc(b).mean())
    if k==0: rand_class,rand_obj=a,b
print('random class caption',np.round(rc,4),'random same-object caption',np.round(ro,4), 'distinct', len(set(rand_class.values())))
# sibling-free: typical class caption without the piece's unbroken object
cache={}
loo={}
for p in paths:
    o=base_object(p)
    if o not in cache: cache[o]=typical_caption([c for q in tr if pc[q]['class']==pc[p]['class'] and base_object(q)!=o for c in pc[q]['captions']]) 
    loo[p]=cache[o]
v=sc(loo); print('true_class without own object',round(float(v.mean()),4),'same caption as with', np.mean([loo[p]==S['true_class'][p] for p in paths]))
# human scores against metric, paper captions
import csv
rows=list(csv.DictReader(open('data/reviewer-scores.csv',encoding='utf-8-sig')))
H=collections.defaultdict(list)
for x in rows:
    if x['score_1']: H[x['path'].strip()].append(float(x['score_1']))
from scipy.stats import spearmanr
idx=[i for i,p in enumerate(paths) if p in H]; h=[np.mean(H[paths[i]]) for i in idx]
print('human n',len(idx),'mean',np.mean(h),'spearman vs cider',spearmanr(h,V['paper_model'][idx]))
# references agreement
ex=np.mean([r[0].strip().lower()==r[1].strip().lower() for r in refs]); print('identical refs',ex)
# class proportions test vs all
a=collections.Counter(v['class'] for v in pc.values()); t=collections.Counter(pc[p]['class'] for p in pm)
print('class test/all',{c:round(t[c]/a[c],3) for c in a})
ff=collections.Counter((base_object(p),p.split('/')[4]) for p in pc); print('pieces per fracture event',collections.Counter(ff.values()))
# CLIP Ref-Text
E=P.CLIPEmbedder('openai/clip-vit-large-patch14','cpu',32,64,None)
rv=[E.texts([r[i] for r in refs]) for i in (0,1)]
def rt(d):
    v=E.texts([d[p] for p in paths]); return np.max([np.clip(P.rowcos(v,x),0,None) for x in rv],axis=0)
T={}
for n,d in [(k,S[k]) for k in ['paper_model','true_class','network_class','network_nearest_piece','same_caption_for_all']]+[('random_class',rand_class),('random_object',rand_obj)]:
    T[n]=rt(d); print('reftext',n,round(float(T[n].mean()),4),R['scores']['sets'].get(n,{}).get('ref_text'))
for n in T:
    if n!='paper_model': print(n,'-paper reftext object-cluster',boot(T[n]-T['paper_model'],obj))
sp=spearmanr(h,T['paper_model'][idx]); print('spearman human vs reftext',sp)
