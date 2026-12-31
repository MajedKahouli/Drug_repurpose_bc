import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,dijkstra
CACHE=Path('major_revision/08_cache/ppi_lcc')
def graph():
    edges=pd.read_csv('data/ppi_edges.tsv',sep='\t',dtype=str); cols={c.lower():c for c in edges}; c1=cols.get('genea',cols.get('protein1',edges.columns[0])); c2=cols.get('geneb',cols.get('protein2',edges.columns[1])); e=edges[[c1,c2]].dropna().to_numpy(); e=e[e[:,0]!=e[:,1]]
    nodes=np.unique(e); u=np.searchsorted(nodes,e[:,0]); v=np.searchsorted(nodes,e[:,1]); g=coo_matrix((np.ones(2*len(u)),(np.r_[u,v],np.r_[v,u])),shape=(len(nodes),len(nodes))).tocsr(); g.data[:]=1
    nc,lab=connected_components(g,directed=False); keep=np.flatnonzero(lab==np.argmax(np.bincount(lab))); return g[keep][:,keep].tocsr(),nodes[keep],nodes,int(nc)
def digest(): return hashlib.sha256(Path('data/ppi_edges.tsv').read_bytes()).hexdigest()
def main():
    g,nodes,allnodes,nc=graph(); CACHE.mkdir(parents=True,exist_ok=True); (CACHE/'meta.json').unlink(missing_ok=True)
    n=len(nodes); matrix=np.lib.format.open_memmap(CACHE/'dist.npy',mode='w+',dtype=np.uint16,shape=(n,n)); maximum=0
    for i in range(0,n,128):
        d=dijkstra(g,directed=False,indices=np.arange(i,min(i+128,n)),unweighted=True)
        if not np.isfinite(d).all() or d.min()<0 or d.max()>65535 or not np.equal(d,np.floor(d)).all(): raise ValueError('Invalid distances')
        matrix[i:i+len(d)]=d; maximum=max(maximum,int(d.max())); print(f'{min(i+128,n)}/{n}',flush=True)
    assert np.all(matrix.diagonal()==0) and np.array_equal(matrix,matrix.T)
    matrix.flush(); np.save(CACHE/'nodes.npy',nodes.astype(str)); np.save(CACHE/'allnodes.npy',allnodes.astype(str)); np.save(CACHE/'degree.npy',np.diff(g.indptr)); meta=dict(ppi_sha256=digest(),nodes=n,components=nc,diameter=maximum); (CACHE/'meta.json').write_text(json.dumps(meta,indent=2)); print(meta)
if __name__=='__main__': main()
