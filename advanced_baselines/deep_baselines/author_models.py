"""Fixed-cutoff adapters around immutable, genuine author implementations.

One model per process: upstream projects use colliding absolute import names.
No future labels/events are supplied to an encoder. See README for adaptations.
"""
from __future__ import annotations
import os,sys,types,importlib.util,random
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
SYSTEM_ENV=os.environ.get('DEEP_SYSTEM_ENV')=='1'
if not SYSTEM_ENV:
    sys.path.insert(0,str(ROOT/'_deps'));sys.path.insert(1,str(ROOT.parent/'_deps'))
if os.name=='nt' and not SYSTEM_ENV:
    _dll_handles=[]
    for path in (ROOT/'_deps'/'torch'/'lib',ROOT.parent/'_deps'/'numpy.libs',ROOT/'_deps'/'numpy.libs',ROOT.parent/'_deps'/'scipy.libs'):
        if path.exists():_dll_handles.append(os.add_dll_directory(str(path)))
import numpy as np
import torch
if SYSTEM_ENV:
    # Bind this interpreter's compiled numerical libraries before the shared
    # pilot adds its Python-3.12-only workspace dependency directory.
    import scipy,sklearn,pandas,threadpoolctl
torch.set_num_threads(2);torch.set_num_interop_threads(2)
REPOS={'TGN':'tgn-d55bbe678acabb9fc3879c408fd1f2e15919667c',
 'DyGFormer':'DyGLib-3aacc36b94b8d2d8293d70a74fdf6d39089b4163',
 'TPNet':'TPNet-7dd0cf49695a581c5c541baeda47c1b5e98e8748',
 'TempME':'TempME-d241a24b859196e9768bc8f8b1490e82da33c477'}

def load_file(name,path,compat=False):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    if compat:
        # NumPy >=2 disallows assigning size-one arrays into scalar slots.
        # This retains exactly the sampled index, with no random draw change.
        source=path.read_text(encoding='utf-8').replace('sampled_idx = np.sort(np.random.randint(0, len(ngb_node), 1))','sampled_idx = int(np.random.randint(0, len(ngb_node), 1)[0])')
        exec(compile(source,str(path),'exec'),mod.__dict__)
    else:spec.loader.exec_module(mod)
    return mod

def adjacency(events,n,T,W):
    mask=(events[:,2]<T)&(events[:,2]>=T-W);ids=np.flatnonzero(mask)+1
    hist=events[mask];adj=[[] for _ in range(n+1)]
    for (u,v,t),eid in zip(hist,ids):
        u=int(u)+1;v=int(v)+1
        adj[u].append((v,int(eid),float(t)));adj[v].append((u,int(eid),float(t)))
    return adj,hist,ids

def vectorized_cooccurrence(self,src_padded_nodes_neighbor_ids,dst_padded_nodes_neighbor_ids):
    """Exact author counts, batched to avoid four GPU transfers per pair."""
    a=src_padded_nodes_neighbor_ids;b=dst_padded_nodes_neighbor_ids
    aa=(a[:,:,None]==a[:,None,:]).sum(-1)
    ab=(a[:,:,None]==b[:,None,:]).sum(-1)
    ba=(b[:,:,None]==a[:,None,:]).sum(-1)
    bb=(b[:,:,None]==b[:,None,:]).sum(-1)
    src=np.stack([aa,ab],axis=-1).astype(np.float32);dst=np.stack([ba,bb],axis=-1).astype(np.float32)
    src[a==0]=0;dst[b==0]=0
    return torch.from_numpy(src).to(self.device),torch.from_numpy(dst).to(self.device)

class AuthorModel(torch.nn.Module):
    def __init__(self,name,events,seed=11,dim=32,neighbors=8,sequence=32,device='cpu'):
        super().__init__();self.name=name;self.events=events;self.n=int(events[:,:2].max())+1
        self.dim=dim;self.neighbors=neighbors;self.device=device;self.seed=seed
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        self.gpu_memory_fraction=float(os.environ.get('DEEP_CUDA_MEMORY_FRACTION','.20'))
        if not 0<self.gpu_memory_fraction<=1:raise ValueError('Invalid GPU memory fraction')
        if device.startswith('cuda'):torch.cuda.set_per_process_memory_fraction(self.gpu_memory_fraction)
        repo=ROOT/'vendor'/REPOS['TGN' if name=='TempME' else name];sys.path.insert(0,str(repo))
        self.node_features=np.zeros((self.n+1,dim),np.float32)
        self.edge_features=np.zeros((len(events)+1,dim),np.float32)
        empty=[[] for _ in range(self.n+1)]
        if name=='DyGFormer':
            from utils.utils import NeighborSampler
            from models.DyGFormer import DyGFormer
            self.sampler_cls=NeighborSampler
            self.encoder=DyGFormer(self.node_features,self.edge_features,NeighborSampler(empty,'recent',seed=seed),
                time_feat_dim=dim,channel_embedding_dim=dim,patch_size=1,num_layers=2,num_heads=2,
                dropout=.1,max_input_sequence_length=sequence,device=device)
            if os.environ.get('DEEP_REFERENCE_COUNTS')!='1':
                co=self.encoder.neighbor_co_occurrence_encoder
                co.count_nodes_appearances=types.MethodType(vectorized_cooccurrence,co)
        elif name=='TPNet':
            from utils.utils import NeighborSampler
            from models.TPNet import TPNet,RandomProjectionModule
            self.sampler_cls=NeighborSampler
            projection=RandomProjectionModule(self.n+1,len(events),1,2,1.,device,False,np.float64(0),False,dim)
            self.encoder=TPNet(self.node_features,self.edge_features,NeighborSampler(empty,'recent',seed=seed),
                dim,.1,projection,2,neighbors,device)
            self.base_projection=projection.random_projections[0].detach().clone()
        else:
            from utils.utils import NeighborFinder
            from model.tgn import TGN
            self.sampler_cls=NeighborFinder
            self.encoder=TGN(NeighborFinder(empty,uniform=False),self.node_features,self.edge_features,
                device,n_layers=2,n_heads=2,dropout=.1,use_memory=True,memory_update_at_start=True,
                message_dimension=dim,memory_dimension=dim,n_neighbors=neighbors,aggregator_type='last')
        output_dim=dim
        if name=='TempME':
            # Optional acceleration/explanation dependencies are not needed by
            # enhance_predict_walks. Disable JIT only; use unchanged author code.
            numba=types.ModuleType('numba');numba.jit=lambda *a,**kw:(a[0] if a and callable(a[0]) else lambda f:f)
            sys.modules['numba']=numba
            scatter=types.ModuleType('torch_scatter')
            def unused_scatter(*a,**kw):raise RuntimeError('Explanation-only scatter is not enabled in enhancement adapter')
            scatter.scatter=unused_scatter;sys.modules['torch_scatter']=scatter
            import utils
            # The upstream constructor reads a complete dataset to construct its
            # explanation prior. Enhancement never uses it; a neutral unused
            # prior prevents that future-data read. No explanation claim is made.
            utils.get_null_distribution=lambda **kw:np.full(12,1/12)
            tr=ROOT/'vendor'/REPOS['TempME']
            self.walk_sampler_cls=load_file('author_tempme_graph',tr/'utils'/'graph.py',compat=True).NeighborFinder
            explainer=load_file('author_tempme_explainer',tr/'models'/'explainer.py')
            base=types.SimpleNamespace(n_feat_th=torch.from_numpy(self.node_features),e_feat_th=torch.from_numpy(self.edge_features),
                node_raw_features=torch.nn.Embedding.from_pretrained(torch.from_numpy(self.node_features)),
                edge_raw_features=torch.nn.Embedding.from_pretrained(torch.from_numpy(self.edge_features)))
            self.enhancer=explainer.TempME(base,'TGN','fixed_cutoff',dim,dim,device=device)
            output_dim=2*dim+12
        self.heads=torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(2*output_dim,output_dim),torch.nn.ReLU(),torch.nn.Linear(output_dim,1)) for _ in range(2)])
        self.to(device);self.cache=None

    def set_window(self,T,W):
        self.T=float(T);self.W=float(W);self.cache=None
        adj,hist,eids=adjacency(self.events,self.n,T,W)
        if self.name in ('DyGFormer','TPNet'):
            sampler=self.sampler_cls(adj,'recent',seed=self.seed)
            if self.name=='DyGFormer':self.encoder.neighbor_sampler=sampler
            else:
                self.encoder.embedding_module.neighbor_sampler=sampler
                p=self.encoder.random_projections
                # Timestamp updates are small scatter operations; CPU replay
                # avoids thousands of GPU synchronization calls. Parameters
                # return to the original device before any differentiable work.
                p.to('cpu');p.device='cpu'
                with torch.no_grad():
                    for r in p.random_projections[1:]:r.zero_()
                    p.random_projections[0].copy_(self.base_projection)
                    p.now_time.fill_(max(0,T-W));p.time_decay_weight=1/max(W/2,1e-9)
                    # Whole timestamp groups prevent artificial within-tie paths.
                    boundaries=np.r_[0,np.flatnonzero(np.diff(hist[:,2]))+1,len(hist)]
                    for a,b in zip(boundaries[:-1],boundaries[1:]):
                        # A calendar window inside an observation gap has no
                        # timestamp group. Its higher-hop projections stay zero.
                        if a==b:continue
                        h=hist[a:b];p.update(h[:,0].astype(np.int64)+1,h[:,1].astype(np.int64)+1,h[:,2])
                    for i,r in enumerate(p.random_projections[1:],1):r.mul_(np.exp(-p.time_decay_weight*(T-float(p.now_time))*i))
                    p.now_time.fill_(T)
                p.to(self.device);p.device=self.device
        else:
            self.encoder.set_neighbor_finder(self.sampler_cls(adj,uniform=False))
            self.encoder.memory.__init_memory__()
            # The original TGN default messages depend on memory/time/edge
            # attributes, not GAT embeddings. This is exactly its message update,
            # omitting unused embeddings, in <=256-event batches without tie splits.
            with torch.no_grad():
                a=0
                while a<len(hist):
                    b=min(a+256,len(hist))
                    while b<len(hist) and hist[b,2]==hist[b-1,2]:b+=1
                    h=hist[a:b];u=h[:,0].astype(np.int64)+1;v=h[:,1].astype(np.int64)+1
                    nodes=np.r_[u,v];self.encoder.update_memory(nodes,self.encoder.memory.messages)
                    self.encoder.memory.clear_messages(nodes)
                    z=torch.zeros((len(h),self.dim),device=self.device)
                    us,ms=self.encoder.get_raw_messages(u,z,v,z,h[:,2],eids[a:b])
                    vs,mt=self.encoder.get_raw_messages(v,z,u,z,h[:,2],eids[a:b])
                    self.encoder.memory.store_raw_messages(us,ms);self.encoder.memory.store_raw_messages(vs,mt)
                    self.encoder.memory.detach_memory();a=b
            if self.name=='TempME':
                self.walk_sampler=self.walk_sampler_cls(adj,bias=0,sample_method='multinomial',device=self.device)
                # Upstream misses the final tied group when constructing its
                # edge-index lookup. Enforce strict preceding-time semantics for
                # every group, including the final group, without changing draws.
                for node,entries in enumerate(adj):
                    times=np.array([e[2] for e in entries])
                    self.walk_sampler.nodeedge2idx[node]={e[1]:int(np.searchsorted(times,e[2],side='left')) for e in entries}
        return len(hist)

    def tgn_embedding(self,nodes):
        enc=self.encoder;times=np.full(len(nodes),self.T)
        mem,last=enc.get_updated_memory(np.arange(self.n+1),enc.memory.messages)
        time_diffs=torch.as_tensor(times,device=self.device).float()-last[nodes]
        return enc.embedding_module.compute_embedding(mem,nodes,times,enc.n_layers,self.neighbors,time_diffs)

    def motif_embedding(self,nodes):
        times=np.full(len(nodes),self.T);np.random.seed(self.seed+int(self.T*1000))
        subgraph=self.walk_sampler.find_k_hop(2,nodes,times,self.neighbors)
        nr,er,tr,anon=self.walk_sampler.find_k_walks(self.neighbors,nodes,2,subgraph)
        patterns=[(1,2,1),(1,2,2),(1,2,3),(1,2,0),(1,3,1),(1,3,3),(1,3,2),(1,3,0),(1,1,3),(1,1,2),(1,1,1),(1,1,0)]
        mapping={p:i for i,p in enumerate(patterns)}
        cat=np.array([mapping[tuple(a)] for a in anon.reshape(-1,3).astype(int)]).reshape(*anon.shape[:-1],1)
        counts=np.zeros((*er.shape,3),np.float32)
        for k,edges in enumerate(er):
            un,inv=np.unique(edges,return_inverse=True)
            freq=np.stack([np.count_nonzero(edges==x,axis=0) for x in un])
            counts[k]=freq[inv].reshape(*edges.shape,3)
        walks=(nr.astype(np.int64),er.astype(np.int64),tr,cat,np.zeros_like(cat))
        return self.enhancer.enhance_predict_walks(walks,times,counts)

    def node_embedding(self,nodes):
        z=self.tgn_embedding(nodes)
        if self.name=='TempME':z=torch.cat([z,self.motif_embedding(nodes)],dim=1)
        return z

    def build_cache(self,batch_size=256):
        if self.name not in ('TGN','TempME'):return
        self.eval()
        with torch.no_grad():self.cache=torch.cat([self.node_embedding(np.arange(a,min(a+batch_size,self.n+1))) for a in range(0,self.n+1,batch_size)])

    def forward(self,pairs,state):
        u=pairs[:,0].astype(np.int64)+1;v=pairs[:,1].astype(np.int64)+1
        if self.name in ('DyGFormer','TPNet'):
            a,b=self.encoder.compute_src_dst_node_temporal_embeddings(u,v,np.full(len(u),self.T))
        elif self.cache is not None:a,b=self.cache[u],self.cache[v]
        else:
            unique,inv=np.unique(np.r_[u,v],return_inverse=True);z=self.node_embedding(unique)
            a,b=z[inv[:len(u)]],z[inv[len(u):]]
        x=torch.cat([a,b],dim=1);both=torch.cat([head(x) for head in self.heads],dim=1)
        return both.gather(1,torch.as_tensor(state,device=self.device).long()[:,None]).squeeze(1)
