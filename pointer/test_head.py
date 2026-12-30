"""Model tests on synthetic entities. No external data, base model, or CUDA needed."""
import torch
import numpy as np
from head import Actions,N,LIMIT
from torch.nn import functional as F

def toy():
    cap=torch.LongTensor([3,3,3,3,8,8,8,8,8,11,11,11])
    marks=[(0,1,0),(0,1,2),(0,2,1),(1,2,2),(3,9,3),(5,7,6),(5,8,6),(9,4,11)]
    actions=[]
    for s in range(len(cap)):
        q,e=N,s
        for i,c,r in marks:
            if i==s:actions.append([s,q,e,c,r]);q,e=c,r
        actions.append([s,q,e,N,s])
    return cap,torch.LongTensor(actions),np.asarray(marks,dtype=np.int64)

def literal(m,x,cap,actions):
    h,key=m.project(x)
    loss=torch.zeros(3,dtype=h.dtype)
    for i,q,e,c,t in actions.tolist():
        prev=m.last_type.weight[q]
        if q!=N:prev=prev+m.last_word(h[e])
        z=h[i]+prev
        z=m.norm(z+m.mix(z))
        gate=m.go(z).squeeze()
        if c==N:
            loss[0]+=F.softplus(gate)
            continue
        loss[0]+=F.softplus(-gate)
        zc=m.category(z)
        start=0 if q==N else q+int(e==cap[i])
        assert start<=c<N
        loss[1]+=torch.logsumexp(zc[start:],dim=0)-zc[c]
        first=e+1 if q==c else i
        assert first<=t<=int(cap[i])
        ts=m.q(z)+m.type_query.weight[c]
        score=torch.stack([torch.dot(ts,key[v])*m.scale+m.bias[c,min(31,v-i)] for v in range(first,int(cap[i])+1)])
        loss[2]+=torch.logsumexp(score,0)-score[t-first]
    return loss/len(cap)

def check():
    cap,rows,truth=toy()
    torch.random.default_generator.manual_seed(4518)
    X=torch.randn(len(cap),64)
    head=Actions(64,48,16).eval()
    xa=X.clone().requires_grad_()
    first,detail=head.objective(xa,cap,rows)
    ga=torch.autograd.grad(first,[xa]+list(head.parameters()))
    xb=X.clone().requires_grad_()
    direct=literal(head,xb,cap,rows)
    gb=torch.autograd.grad(direct.sum(),[xb]+list(head.parameters()))
    jac=max((u-v).abs().max().item() for u,v in zip(ga,gb))
    err=(detail-direct.detach()).abs().max().item()
    assert err<2.e-6 and jac<2.e-6,(err,jac)
    initial=first.item()
    opt=torch.optim.AdamW(head.parameters(),lr=.01,weight_decay=.01)
    # No dropout during this inverse test. Fit exactly the eight synthetic tuples.
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        loss,_=head.objective(X,cap,rows)
        loss.backward();opt.step()
    result,steps=head.decode(X,cap)
    assert np.array_equal(result,truth) and steps==[5,2,1]
    # Appended words in another sentence cannot change an earlier pointer.
    modified=X.clone();modified[4:]*=-2
    q,_=head.decode(modified,cap)
    assert np.array_equal(q[q[:,0]<4],truth[truth[:,0]<4])
    z,_=head.decode(X[:4],cap[:4])
    assert np.array_equal(z,truth[truth[:,0]<4])
    with torch.no_grad():
        head.go.weight.zero_();head.go.bias.zero_()
        empty,trace=head.decode(X,cap)
        assert not len(empty) and not trace
        head.go.bias.fill_(1.)
        head.category.weight.zero_();head.category.bias.zero_()
        head.q.weight.zero_();head.q.bias.zero_();head.type_query.weight.zero_();head.bias.zero_()
        try:head.decode(X,cap)
        except RuntimeError as e:assert 'non-terminating' in str(e)
        else:raise AssertionError('termination guard')
    return dict(grad_error=jac,loss_error=err,initial=initial,final=float(loss.detach()),events=len(truth),rounds=steps,empty=True,guard=True,isolated=True)
if __name__=='__main__':print(check())
