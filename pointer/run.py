"""Fit the first-word pointer model and generate typed spans for a blind split."""
from pathlib import Path
import argparse,random,time,os,json,sys
import numpy as np
import torch
from safetensors.torch import save_file,load_file
from transformers import get_linear_schedule_with_warmup as schedule
import learner as network
from loader import Side,info,sha,sealed
LR=(1.5e-4,8.e-4)
assert __debug__

def log(event,**kw):
    print(json.dumps(dict(event=event,**kw),allow_nan=False),flush=True)

def make_model(base,use):
    random.seed(45);np.random.seed(45)
    if use:torch.manual_seed(45)
    else:torch.random.default_generator.manual_seed(45)
    m=network.PointerModel(base,'sdpa')
    assert m.encoder.config._attn_implementation=='sdpa' and m.encoder.config.tie_word_embeddings
    assert sum(not p.requires_grad for p in m.parameters())==398
    if use:m.cuda()
    init=m.switch()
    assert all(p.device.type==('cuda' if use else 'cpu') for p in m.parameters())
    assert all(p.dtype==(torch.float32 if p.requires_grad else torch.bfloat16) for p in m.parameters())
    assert all(not p.requires_grad or p.is_leaf for p in m.parameters())
    log('initial',**init)
    return m,init
def optim(model):
    groups=[dict(params=[p for p in part.parameters() if p.requires_grad],lr=lr)
            for part,lr in zip((model.encoder,model.head),LR)]
    return torch.optim.AdamW(groups,weight_decay=.01,eps=1.e-8,foreach=True)
def arrays(b,device='cuda'):
    return [torch.as_tensor(b[k],dtype=torch.long,device=device) for k in ('ids','first','last','cap','actions') if k in b]
def update(model,opt,b,check):
    model.train()
    opt.zero_grad(set_to_none=True)
    loss,parts=model(*arrays(b))
    loss.backward()
    params=[p for p in model.parameters() if p.requires_grad]
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    if check:
        assert all((p.grad is not None)==p.requires_grad for p in model.parameters())
        grad=torch.stack([p.grad.abs().sum() for n,p in model.named_parameters() if p.requires_grad and n.endswith('.b')])
        assert len(grad)==252 and bool((grad>0).all())
        log('gradient',tensors=len(params),nonzero_b=len(grad),grad_min=float(grad.min()),frozen_gradients=0)
    opt.step()
    values=torch.cat((loss.detach().view(1),norm.detach().view(1),parts)).cpu().tolist()
    assert np.isfinite(values).all() and values[0]>=0 and values[1]>=0
    return values
def train(tr,model,out):
    steps=len(tr.order)
    warm=round(.1*steps)
    assert steps>10
    opt=optim(model);sched=schedule(opt,warm,steps)
    rows=[];t=time.monotonic()
    for i in range(steps):
        lr=sched.get_last_lr()
        row=update(model,opt,tr.batch(i),i==0)
        sched.step();rows.append(row+lr)
        if not (i+1)%25 or i==steps-1:
            log('update',i=i+1,row=row,lr=lr)
    assert len(rows)==steps and rows[0][-2:]==[0.,0.] and rows[warm][-2:]==list(LR)
    assert sched.get_last_lr()==[0.,0.]
    duration=time.monotonic()-t
    opt.zero_grad(set_to_none=True)
    delta=model.delta()
    assert all(torch.isfinite(v).all() for v in delta.values())
    dest=out/'delta.safetensors';assert not os.path.lexists(dest)
    save_file(delta,str(dest),metadata={'step':str(steps)})
    value=network.digest(delta)
    assert network.digest(load_file(str(dest),device='cpu'))==value
    return dict(steps=steps,train_seconds=duration,delta=value)

def project(words,ix,ent):
    assert ent.ndim==2 and ent.shape[1]==3 and ent.dtype==np.int64
    a,b,c=ent.T
    assert np.all((a>=0)&(a<=c)&(c<len(ix))&(b>=0)&(b<10))
    left=words[ix[a]];right=words[ix[c]]
    assert np.array_equal(left[:,:2],right[:,:2])
    assert np.array_equal(right[:,2]-left[:,2],c-a)
    return np.column_stack([left[:,:3],right[:,2],b]).astype('<i4')
def predict(va,model,out):
    assert not va.train
    model.eval()
    t=time.monotonic()
    seen=np.zeros(len(va.words),dtype=np.int32)
    lists=[];all_depth=[]
    with torch.inference_mode():
        for i in range(len(va.order)):
            b=va.batch(i);ix=b['ix']
            assert 'actions' not in b and not seen[ix].any() and len(np.unique(ix))==len(ix)
            ent,depths=model(*arrays(b))
            assert sum(depths)==len(ent)
            all_depth.append(depths)
            lists.append(project(va.words,ix,ent))
            seen[ix]+=1
            if (i+1)%25==0:log('blind',batches=i+1,words=int(seen.sum()))
    assert np.all(seen==1) and len(lists)==len(va.order)
    z=np.concatenate(lists)
    mat=np.ascontiguousarray(z[np.lexsort(z.T[::-1])],dtype='<i4')
    assert len(mat)==len(set(map(tuple,mat.tolist()))) and mat.tolist()==sorted(mat.tolist())
    p=out/'pred.npy'
    with p.open('xb') as f:
        np.save(f,mat,allow_pickle=False)
        f.flush();os.fsync(f.fileno())
    assert np.array_equal(np.load(p,allow_pickle=False),mat)
    return dict(spans=sha(p.read_bytes()),seconds=time.monotonic()-t)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base','data','out'):
        parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('--resume',type=Path,help='Use an already fitted pointer directory, skipping training.')
    a=parser.parse_args()
    torch.set_num_threads(4)
    assert torch.cuda.device_count()==1
    root=a.data.resolve()
    inputs=info(root)
    tr=None if a.resume else Side(root,True)
    va=Side(root,False)
    a.out.mkdir(parents=True,exist_ok=False)
    model,init=make_model(a.base,True)
    if tr is not None:
        rec=train(tr,model,a.out)
    else:
        old=json.loads((a.resume/'pointer.json').read_bytes())
        assert old['train_npz']==inputs['train']['sha256'] and old['train_file']==inputs['train_file']
        state=load_file(str(a.resume/'delta.safetensors'),device='cpu')
        assert old['delta']==network.digest(state) and old['initial']==init
        model.load_delta(state)
        assert old['delta']==network.digest(model.delta())
        rec=dict(delta=old['delta'])
    rec.update(initial=init,train_npz=inputs['train']['sha256'],train_file=inputs['train_file'],blind_file=inputs['blind_file'])
    rec.update(predict(va,model,a.out))
    torch.cuda.synchronize()
    with (a.out/'pointer.json').open('x',encoding='utf8') as f:json.dump(rec,f,allow_nan=False)

if __name__=='__main__':main()
