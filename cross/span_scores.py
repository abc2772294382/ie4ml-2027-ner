"""Train the SciBERT paper folds or export the raw scores of a fixed third-epoch checkpoint."""
import argparse
import json
from pathlib import Path
import random

from systems import use
use('scibert')
import recipe
import signals as sig

def split(raw,groups,fold):
    keys=[d['doc_id'] for d in raw]
    seq=sorted(keys)
    random.Random(45).shuffle(seq)
    assert len(set(keys))==len(keys)==80
    assert groups==[[k for k in keys if k in set(seq[i::4])] for i in range(4)]
    held=set(groups[fold])
    train=[d for d in raw if d['doc_id'] not in held]
    docs=[dict(doc_id=d['doc_id'],sentences=d['sentences']) for d in raw if d['doc_id'] in held]
    assert len(train)==60 and len(docs)==20
    assert not {d['doc_id'] for d in train} & held
    return train,docs

def score_batches(api,model,rows):
    # Same forward and item order as the full model. Retain every type, before thresholding.
    import numpy as np
    torch=api.torch
    positions=[]
    values=[]
    model.eval()
    with torch.no_grad():
        for batch in api.batches(rows,False):
            ids,mask,spans,_=api.tensors(batch,model.encoder.device)
            with torch.autocast(model.encoder.device.type,dtype=torch.bfloat16):
                scores=model(ids,mask,spans).sigmoid().cpu().numpy()
            assert np.isfinite(scores).all()
            values.append(scores)
            for _,items,_,locs in batch:
                pos=0
                for i,j,n in locs:
                    positions.append(np.column_stack([np.full(n,i),np.full(n,j),items[pos:pos+n,3:5]]))
                    pos+=n
                assert pos==len(items)
    return np.concatenate(positions).astype(np.int32),np.concatenate(values)

def train_three(api,model,tr):
    torch=api.torch
    count=sum(1 for _ in api.batches(tr,False))
    groups=[dict(params=model.encoder.parameters(),lr=3e-5),
            dict(params=[p for k,p in model.named_parameters() if not k.startswith('encoder.')],lr=5e-4)]
    opt=torch.optim.AdamW(groups,weight_decay=.01,eps=1e-8,foreach=True)
    steps=count*3
    sched=api.get_linear_schedule_with_warmup(opt,round(.1*steps),steps)
    for ep in range(1,4):
        model.train()
        for n,batch in enumerate(api.batches(tr,True),1):
            opt.zero_grad(set_to_none=True)
            ids,mask,spans,y=api.tensors(batch,model.encoder.device)
            with torch.autocast(model.encoder.device.type,dtype=torch.bfloat16):
                logits=model(ids,mask,spans)
            loss=api.objective(logits,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            value=loss.item()
        assert n==count
        print('epoch',ep,'batches',count,'last loss',value)
    return count

def main():
    cmd=argparse.ArgumentParser(description=__doc__)
    sub=cmd.add_subparsers(dest='mode',required=True)
    for name in ('fold','export'):
        c=sub.add_parser(name)
        for key in ('base','out')+(('train','groups') if name=='fold' else ('checkpoint','blind')):
            c.add_argument('--'+key,required=True,type=Path)
        if name=='fold':
            c.add_argument('--fold',required=True,type=int,choices=range(4))
        else:
            c.add_argument('--split',required=True,choices=['validation','evaluation'])
    a=cmd.parse_args()
    import model as api
    import numpy as np
    assert api.torch.cuda.device_count()==1 and api.WIDTH==12 and api.EPOCHS==3 and api.BATCH==16
    recipe.check_base(a.base)
    assert tuple(recipe.CLASSES)==sig.LABELS and recipe.SEED==45
    api.seed()
    tok=api.tokenizer_for(a.base)
    model=api.SpanClassifier(a.base).to('cuda:0')
    meta=dict(seed=45,epochs=3,extra=0,width=12,batch=16,labels=sig.LABELS,
              base_sha256=recipe.sha(a.base/'pytorch_model.bin'))
    if a.mode=='fold':
        raw=recipe.labelled(a.train,'train')
        train,docs=split(raw,sig.load_json(a.groups),a.fold)
        del raw
        meta.update(fold=a.fold,training_ids=[d['doc_id'] for d in train],train_sha256=sig.sha(a.train),
                    groups_sha256=sig.sha(a.groups),selection='fixed_epoch_3')
    else:
        docs=recipe.blind(a.blind,a.split)
        with api.safe_open(str(a.checkpoint),framework='pt',device='cpu') as f:
            info=f.metadata() or {}
            assert info['epoch']=='3' and info['seed']=='45' and json.loads(info['labels'])==recipe.CLASSES
        model.load_state_dict(api.load_file(str(a.checkpoint),device='cpu'),strict=True)
        meta.update(checkpoint_sha256=recipe.sha(a.checkpoint),blind_sha256=sig.sha(a.blind))
    a.out.mkdir(exist_ok=False,parents=True)
    assert all(set(d)=={'doc_id','sentences'} for d in docs)
    rows=api.pack(docs,tok)
    if a.mode=='fold':
        tr=api.pack(train,tok)
        meta['steps_per_epoch']=train_three(api,model,tr)
    coords,scores=score_batches(api,model,rows)
    expected=sum(sum(min(12,n) for n in range(1,len(s)+1)) for d in docs for s in d['sentences'])
    assert coords.shape==(expected,4) and scores.shape==(expected,10)
    meta['scoring_ids']=[d['doc_id'] for d in docs]
    archive=a.out/'scores.npz'
    np.savez_compressed(archive,coords=coords,scores=scores,doc_ids=meta['scoring_ids'],labels=sig.LABELS)
    meta['scores_sha256']=sig.sha(archive)
    if a.mode=='fold':
        sig.compact(archive,docs,a.out/'short.npz','span')
        meta['short_sha256']=sig.sha(a.out/'short.npz')
    recipe.write_new(a.out/'config.json',(json.dumps(meta,indent=2)+'\n').encode())
    print('score rows',expected,'sha256',meta['scores_sha256'])

if __name__=='__main__':main()
