import sys, json, numpy as np, torch, collections
sys.path.insert(0,'.')
sys.path.insert(1,'scratch/paper')
from pathlib import Path
import eval_captions as P
from fracture_baseline_lib.caption_table_and_split import *
from fracture_baseline_lib.small_point_network import *
torch.set_num_threads(12)
D=Path('data')
pc=load_reference_captions(D); pm=load_paper_model_captions(D)
st=np.load('points.npz'); allpts=st['points']; row={p:i for i,p in enumerate(st['paths'].tolist())}
test_all=sorted(p for p in pm if p in row)
C=P.CiderR([pc[p]['captions'] for p in test_all],4,6.0)
objs=sorted({base_object(p) for p in pc if p in row}); perm=np.random.default_rng(0).permutation(len(objs))
K=3; fold={objs[i]:n%K for n,i in enumerate(perm)}
out={}
for k in range(K):
    test=[p for p in test_all if fold[base_object(p)]==k]
    train=sorted(p for p in pc if p not in pm and p in row and fold[base_object(p)]!=k)
    order=train+test
    cn=sorted({pc[p]['class'] for p in order}); on=sorted({base_object(p) for p in train})
    ci=np.array([cn.index(pc[p]['class']) for p in order]); oi=np.array([on.index(base_object(p)) if base_object(p) in on else -1 for p in order])
    n=len(train); sh=np.random.default_rng(0).permutation(n)
    model,data,log=train_small_point_network(allpts[[row[p] for p in order]],ci,oi,sh[n//10:],sh[:n//10])
    summ,cs,_=embed_all(model,data); pred=cs.argmax(1).numpy()
    near=nearest_training_piece(summ[n:],summ[:n])
    by=collections.defaultdict(list)
    for p in train: by[pc[p]['class']]+=pc[p]['captions']
    typ={c:typical_caption(v) for c,v in by.items()}
    for j,p in enumerate(test):
        out[p]={'network_class':typ[cn[pred[n+j]]],'true_class':typ[pc[p]['class']],'nearest':pc[order[near[j]]]['captions'][0],
                'paper':pm[p][0],'acc':bool(pred[n+j]==ci[n+j])}
    print('fold',k,'n test',len(test),'acc',np.mean([out[p]['acc'] for p in test]),flush=True)
json.dump(out,open('grouped.json','w'))
paths=sorted(out); obj=np.array([base_object(p) for p in paths])
V={m:np.array([C.score(out[p][m],pc[p]['captions']) for p in paths]) for m in ['paper','true_class','network_class','nearest']}
def boot(d):
    rng=np.random.default_rng(1); u,inv=np.unique(obj,return_inverse=True); s=np.bincount(inv,d); c=np.bincount(inv)
    i=rng.integers(0,len(u),(5000,len(u))); m=s[i].sum(1)/c[i].sum(1); return round(float(d.mean()),4),np.percentile(m,[2.5,97.5]).round(4).tolist()
print('n',len(paths),'acc',np.mean([out[p]['acc'] for p in paths]))
for m in V: print(m,'cider',round(float(V[m].mean()),4),'minus paper',boot(V[m]-V['paper']))
E=P.CLIPEmbedder('openai/clip-vit-large-patch14','cpu',32,64,None)
rv=[E.texts([pc[p]['captions'][i] for p in paths]) for i in (0,1)]
T={}
for m in V:
    v=E.texts([out[p][m] for p in paths]); T[m]=np.max([np.clip(P.rowcos(v,x),0,None) for x in rv],axis=0)
for m in V: print(m,'reftext',round(float(T[m].mean()),4),'minus paper',boot(T[m]-T['paper']))
