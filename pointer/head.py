"""Autoregressive lists of (type, end) at each start. Start positions are processed in parallel."""
import torch
from torch import nn
import torch.nn.functional as F
from math import sqrt
import numpy as np
N=10
LIMIT=8
MASK=-1.e8

class Actions(nn.Module):
    def __init__(self,features=5120,hidden=512,dimension=128):
        super().__init__()
        self.embed=nn.Sequential(nn.Dropout(.1),nn.Linear(features,hidden),nn.GELU(),nn.LayerNorm(hidden),nn.Dropout(.1))
        self.last_type=nn.Embedding(N+1,hidden)
        self.last_word=nn.Linear(hidden,hidden,bias=False)
        self.mix=nn.Sequential(nn.Linear(hidden,hidden),nn.GELU(),nn.LayerNorm(hidden),nn.Dropout(.1))
        self.norm=nn.LayerNorm(hidden)
        self.go=nn.Linear(hidden,1)
        self.category=nn.Linear(hidden,N)
        self.q=nn.Linear(hidden,dimension)
        self.type_query=nn.Embedding(N,dimension)
        self.key=nn.Linear(hidden,dimension,bias=False)
        self.bias=nn.Parameter(torch.zeros((N,32)))
        with torch.no_grad():self.go.bias.fill_(-2.)
        self.scale=1/sqrt(dimension)
    def project(self,x):
        h=self.embed(F.layer_norm(x,(x.size(-1),)))
        return h,self.key(h)
    def state(self,h,cap,start,prev,tip):
        first=prev==N
        earlier=self.last_word(h.index_select(0,tip))
        q=h.index_select(0,start)+self.last_type(prev)+earlier*(~first).float().unsqueeze(-1)
        z=self.norm(q+self.mix(q))
        ids=torch.arange(N,device=h.device).view(1,-1)
        allowed=first[:,None] | (ids>prev[:,None]) | ((ids==prev[:,None]) & (tip<cap.index_select(0,start))[:,None])
        return z,self.go(z).squeeze(-1),self.category(z).masked_fill(~allowed,MASK),allowed
    def point(self,key,z,cap,start,prev,tip,t):
        # Key rows are ordered by original words inside each pack, with no PAD keys.
        q=self.q(z)+self.type_query(t)
        scores=(q@key.T)*self.scale
        cols=torch.arange(len(key),device=key.device)
        left=torch.where(prev==t,tip+1,start)
        dist=(cols[None,:]-start[:,None]).clamp_(0,31)
        length=self.bias.index_select(0,t).gather(1,dist)
        legal=(cols[None,:]>=left[:,None])&(cols[None,:]<=cap.index_select(0,start)[:,None])
        return (scores+length).masked_fill(~legal,MASK)
    def objective(self,x,cap,actions):
        h,key=self.project(x)
        st,prev,tip,lbl,finish=actions.unbind(1)
        z,more,typ,legal=self.state(h,cap,st,prev,tip)
        pos=torch.nonzero(lbl!=N,as_tuple=False).flatten()
        gate=F.binary_cross_entropy_with_logits(more,(lbl!=N).float(),reduction='sum')
        if pos.numel():
            typeloss=F.cross_entropy(typ.index_select(0,pos),lbl[pos],reduction='sum')
            end=self.point(key,z[pos],cap,st[pos],prev[pos],tip[pos],lbl[pos])
            endloss=F.cross_entropy(end,finish[pos],reduction='sum')
        else:typeloss=endloss=gate*0
        denom=len(st)-len(pos)
        assert denom>0
        parts=torch.stack([gate,typeloss,endloss])/denom
        return parts.sum(),parts.detach()
    @torch.no_grad()
    def decode(self,x,cap):
        assert not self.training
        h,key=self.project(x)
        start=torch.arange(len(h),device=h.device)
        prev=torch.full_like(start,N);tip=start.clone()
        out=[];depths=[]
        finite=torch.isfinite(h).all() & torch.isfinite(key).all()
        for step in range(LIMIT+1):
            z,gate,typ,legal=self.state(h,cap,start,prev,tip)
            finite=finite & torch.isfinite(gate).all() & torch.isfinite(typ).all()
            live=(gate>0)&legal.any(1)
            ix=torch.nonzero(live,as_tuple=False).flatten()
            if ix.numel()==0:break
            if step==LIMIT:raise RuntimeError('non-terminating action list')
            st=start[ix]
            t=typ.index_select(0,ix).argmax(1)
            scores=self.point(key,z[ix],cap,st,prev[ix],tip[ix],t)
            finite=finite & torch.isfinite(scores).all()
            end=scores.argmax(1)
            out.append(torch.stack([st,t,end],1))
            depths.append(len(st))
            prev=t;tip=end;start=st
        assert bool(finite)
        if not out:return np.empty((0,3),np.int64),depths
        result=torch.cat(out,0).cpu().numpy()
        s,c,r=result.T
        assert np.all((s<=r)&(r<=cap.cpu().numpy()[s])) and np.all((c>=0)&(c<N))
        assert len(result)==len(set(map(tuple,result.tolist())))
        seq=np.argsort(s,kind='stable')
        assert result[seq].tolist()==sorted(result.tolist())
        return result[seq],depths
