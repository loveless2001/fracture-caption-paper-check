import sys, collections, numpy as np, json
sys.path.insert(0,'.')
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from fracture_baseline_lib.piece_points_from_compressed_mesh import points_of_wanted_pieces
from fracture_baseline_lib.caption_table_and_split import *
Z=sys.argv[1]
def f(j): return points_of_wanted_pieces(Z,*j)
if __name__=='__main__':
    jobs=collections.defaultdict(list)
    for p in load_reference_captions(Path('data')): jobs[base_object(p)].append([*fracture_folder_and_piece(p),p])
    with ProcessPoolExecutor(5) as ex: R=list(ex.map(f,sorted(jobs.items())))
    paths=[p for r in R for p in r['paths']]
    pts=np.concatenate([r['points'] for r in R]); np.savez('points.npz',paths=np.array(paths),points=pts)
    print(len(paths),sum(r['closed'] for r in R),sum(len(r['missing']) for r in R))
