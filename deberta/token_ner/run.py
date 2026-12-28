"""Per-token multi-label control. One visible accelerator. Never receives validation gold."""
import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from safetensors.torch import save_file,load_file
from transformers import get_linear_schedule_with_warmup

from span_ner.deberta.tokenization import Words
from span_ner.packing import LABELS,pack,batches
from span_ner.run import guard,log,read,sha,timer
from .model import TokenModel,objective,test_loss
from .tags import C,collate,encode,owned,restore,segments,untag,viterbi


def forward(model,rows,pad,targets=None):
    ids,mask,f,l,y = [torch.from_numpy(v).to("cuda") for v in collate(rows,pad,targets)]
    with torch.autocast("cuda",dtype=torch.bfloat16):
        z = model(ids,mask,f,l)
    return z,y


def step(model,optimizer,rows,pad,targets):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = objective(*forward(model,rows,pad,targets))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    value = loss.item()
    assert np.isfinite(value)
    optimizer.step()
    return value,norm.item()


@torch.no_grad()
def predict(model,rows,docs,args,stem):
    guard()
    model.eval()
    t = timer()
    def stream():
        for group in batches(rows,args.batch):
            z,_ = forward(model,group,args.pad)
            yield from zip(group,z.cpu().numpy())
    scores = restore(rows,docs,stream())
    pred = segments(docs,scores,0.)
    filename = args.out/(stem+".jsonl")
    count = 0
    with filename.open("x",encoding="utf8",newline="\n") as f:
        for d,labels in zip(docs,pred):
            groups = [sorted(g) for g in labels]
            count += sum(map(len,groups))
            row = dict(doc_id=d["doc_id"],sentences=d["sentences"],predicted_ner=groups,
                       predicted_rel=[[] for _ in groups])
            f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
    guard()
    dest = args.out/(stem+".npz")
    np.savez_compressed(dest,logits=np.concatenate(scores),labels=np.asarray(LABELS),
                        tags=np.asarray(["O","B","I","L","U"]),lengths=np.asarray(list(map(len,scores))))
    log("prediction",seconds=timer()-t,name=filename.name,predicted=count,sha256=sha(filename),
        score_sha256=sha(dest),score_bytes=dest.stat().st_size)


def overfit(model,opt,rows,targets,args):
    # One complete train-only group, never cut a sentence for the smoke evaluation.
    group = next(g for g in batches(rows,args.batch) if len(g)==args.batch and
                 sum(len(r.gold) for r in g)>100 and all(owned(r)==len(r.first) for r in g))
    expected = {(j,i,k,c) for j,r in enumerate(group) for c,i,k in r.gold}
    pieces = sum(len(r.pieces) for r in group)
    costs = []
    log("smoke_batch",packs=len(group),pieces=pieces,positives=len(expected))
    for n in range(1,61):
        t=timer()
        loss,grad=step(model,opt,group,args.pad,targets)
        costs.append(timer()-t)
        if n==1:
            initial=loss
        if n==1 or not n%10:
            model.eval()
            with torch.no_grad():
                z = forward(model,group,args.pad)[0].cpu().numpy()
            pred=set()
            for j,r in enumerate(group):
                cuts=np.r_[0,1+np.flatnonzero(np.diff(r.sentence)),len(r.first)]
                for a,b in zip(cuts[:-1],cuts[1:]):
                    tags=viterbi(z[j:j+1,a:b],[b-a])[0]
                    for (x,y,label),_ in untag(tags,int(a)):
                        pred.add((j,x,y,LABELS.index(label)))
            tp=len(pred&expected)
            f1=2*tp/(len(pred)+len(expected))
            log("overfit",step=n,loss=loss,gradient=grad,tp=tp,predicted=len(pred),
                exact_f1=f1,seconds=costs[-1])
            if n>=10 and f1>=.90 and loss<initial*.5:
                warm=float(np.median(costs[2:]))
                log("smoke_ok",median_seconds=warm,pieces_per_second=pieces/warm,
                    train_seconds_estimate=warm*len(batches(rows,args.batch))*args.epochs)
                return
    raise RuntimeError("training batch failed the overfit gate")


def fit(model,opt,tr,targets,va,docs,args):
    count=len(batches(tr,args.batch))
    steps=count*args.epochs
    scheduler=get_linear_schedule_with_warmup(opt,round(.1*steps),steps)
    for ep in range(1,args.epochs+1):
        t=timer()
        losses=[]
        for i,group in enumerate(batches(tr,args.batch,True),1):
            value,grad=step(model,opt,group,args.pad,targets)
            losses.append(value)
            scheduler.step()
            if i==1 or i%50==0 or i==count:
                log("step",epoch=ep,step=i,seconds=timer()-t,loss=value,
                    mean_loss=float(np.mean(losses)),gradient=grad,lr=scheduler.get_last_lr())
        assert len(losses)==count
        predict(model,va,docs,args,f"epoch{ep}")
        log("select",epoch=ep)
        action=sys.stdin.readline().strip()
        if action=="stop":
            break
        if action=="keep":
            guard()
            dest=args.out/"best.safetensors"
            tmp=args.out/"improved.safetensors"
            save_file(model.state_dict(),str(tmp),metadata={"epoch":str(ep),"labels":json.dumps(LABELS)})
            digest=sha(tmp)
            tmp.replace(dest)
            log("checkpoint",epoch=ep,sha256=digest)
        elif action!="next":
            raise RuntimeError("controller disconnected")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode", choices=["smoke","train","predict"])
    for k,default in (("base","base"),("train","train.jsonl"),("input","blind.jsonl"),
                      ("checkpoint","fit/best.safetensors")):
        p.add_argument("--"+k,type=Path,default=Path(default))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=6)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--seed",type=int,default=45)
    p.add_argument("--encoder-lr",type=float,default=8e-6)
    p.add_argument("--head-lr",type=float,default=5e-4)
    args=p.parse_args()
    assert __debug__ and torch.cuda.device_count()==1
    guard()
    args.out.mkdir(parents=True,exist_ok=False)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    begin=timer()
    tok=Words(args.base)
    args.pad=tok.pad_token_id
    cfg=dict(vars(args),labels=LABELS,lanes=2,tags=["O","B","I","L","U"],background_weight=.25,
             gamma=1,threshold=0,torch=torch.__version__,python=sys.version,cmd=sys.argv[1:],
             model="microsoft/deberta-v3-large",revision="64a8c8eab3e352a784c658aef62be1662607476f")
    (args.out/"config.json").write_text(json.dumps(cfg,default=str,indent=2)+"\n")
    test_loss()
    log("objective_ok")
    if args.mode!="predict":
        docs=read(args.train,True)
        tr,stats=pack(docs,tok,training=True)
        targets=[encode(d) for d in docs]
        assert (len(docs),stats["roundtrip"],stats["negative_sentences"],stats["words"],
                stats["packs"])==(80,49389,5026,551842,3163)
        assert sum(owned(r) for r in tr)==stats["words"]
        assert sum(int(((t==1)|(t==4)).sum()) for t in targets)==49389
        for d,y in zip(docs,targets):
            offset=0
            for s,g in zip(d["sentences"],d["ner"]):
                n=len(s)
                assert {e for e,_ in untag(y[offset:offset+n],offset)}==set(map(tuple,g))
                offset+=n
        log("train_data",steps=len(batches(tr,args.batch)),**stats)
    if args.mode!="smoke":
        val=read(args.input)
        if args.mode=="train":
            assert len(val)==10 and not {d["doc_id"] for d in val}&{d["doc_id"] for d in docs}
        va,stats=pack(val,tok)
        log("blind_data",**stats)
    model=TokenModel(args.base).to("cuda")
    log("ready",parameters=sum(p.numel() for p in model.parameters()),seconds=timer()-begin)
    if args.mode=="predict":
        model.load_state_dict(load_file(str(args.checkpoint),device="cpu"),strict=True)
        log("loaded",sha256=sha(args.checkpoint))
        predict(model,va,val,args,"predictions")
    else:
        opt=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=args.encoder_lr),
                              dict(params=model.head.parameters(),lr=args.head_lr)],
                             weight_decay=.01,eps=1.e-8,foreach=True)
        if args.mode=="smoke":
            overfit(model,opt,tr,targets,args)
        else:
            fit(model,opt,tr,targets,va,val,args)
    log("done",seconds=timer()-begin)


if __name__=="__main__":
    main()
