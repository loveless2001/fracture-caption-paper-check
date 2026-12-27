import sys, io, zipfile, collections, numpy as np, igl, tempfile, os
sys.path.insert(0,'.')
from fracture_baseline_lib.piece_points_from_compressed_mesh import *
from fracture_baseline_lib.caption_table_and_split import *
from pathlib import Path
from scipy.sparse import load_npz
Z=sys.argv[1]
pc=load_reference_captions(Path('data'))
jobs=collections.defaultdict(list)
for p in pc: jobs[base_object(p)].append((*fracture_folder_and_piece(p),p))
ar=zipfile.ZipFile(Z); names=set(ar.namelist())
bases=sorted(jobs); rng=np.random.default_rng(0)
chosen=[bases[i] for i in rng.choice(len(bases),30,replace=False)]
st=collections.Counter(); tmp=tempfile.mkdtemp()
def keyset(v,f): return collections.Counter(tuple(sorted(tuple(np.round(v[i],9)) for i in t)) for t in f)
for base in chosen:
    m=next((n for n in names if n.endswith(f'/{base}/compressed_mesh.obj')),None)
    if not m: st['missing obj']+=1; continue
    d=m.rsplit('/',1)[0]; txt=ar.read(m)
    V,F=read_plain_obj(txt.decode())
    open(tmp+'/m.obj','wb').write(txt); Vi,Fi=igl.read_triangle_mesh(tmp+'/m.obj')[:2]
    st['same order']+= (Vi.shape==V.shape and np.allclose(Vi,V,atol=1e-6) and np.array_equal(Fi,F))
    st['objects']+=1
    M=load_npz(io.BytesIO(ar.read(d+'/compressed_data.npz')))
    for frac,piece,path in [jobs[base][i] for i in rng.choice(len(jobs[base]),min(8,len(jobs[base])),replace=False)]:
        lab=np.load(io.BytesIO(ar.read(f'{d}/{frac}/compressed_fracture.npy')))
        vl=M@lab
        st['labels non-integer']+=int(np.abs(vl-np.rint(vl)).max()>1e-6)
        fl=np.rint(vl)[F]
        st['faces mixed label']+=int((fl!=fl[:,:1]).any())
        own=F[fl[:,0]==piece]
        v,f=piece_surface(V,own)
        # dataset's decompress.py
        r=igl.remove_unreferenced(Vi,Fi[vl[Fi[:,0]]==piece]); vi,fi=r[0],r[1]
        ui,I,J=igl.remove_duplicate_vertices(vi,fi,1e-10)[:3]
        J=np.asarray(J).ravel(); gi=J[fi]
        ffi=np.asarray(igl.resolve_duplicated_faces(gi)[0]).reshape(-1,3)
        nv,nf=igl.remove_unreferenced(ui,ffi)[:2]
        a,b=keyset(v,f),keyset(nv,nf)
        st['pieces']+=1; same=a==b; st['identical face sets']+=same
        cm=is_closed_surface(f); cr=is_closed_surface(nf)
        st['closed mine']+=cm; st['closed ref']+=cr
        if not same: st['diff: faces mine-only']+=sum((a-b).values()); st['diff: ref-only']+=sum((b-a).values())
        if not cm:
            e=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1); _,c=np.unique(e,axis=0,return_counts=True)
            st['open edges(count1)']+=int((c==1).sum()); st['nonmanifold edges(>2)']+=int((c>2).sum()); st['odd edges']+=int((c%2==1).sum())
        # winding: outward normals -> positive volume
        vol=np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum()/6
        st['positive volume']+=vol>0
print(st)
