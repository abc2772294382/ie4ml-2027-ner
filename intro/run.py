"""Fixed three-epoch double-pass classifier with a same-document whole-word prefix."""
import argparse
import json
import os
from pathlib import Path
import random

os.environ.update(HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                  TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
import numpy as np
import torch
import transformers
from transformers import get_linear_schedule_with_warmup
from safetensors.torch import load_file,save_file

from token_ner.model import test_loss
from token_ner.evidence import read
from token_ner.folds import provenance,digest
from token_ner.tags import LABELS,restore,segments
from qwen_ner.assets import LOCK,REV,REPO,sha
from qwen_ner.data import TRAIN,GROUP,disconnected
from .packing import Words,pack,audit,batches
from qwen_ner.model import Recognizer,RANK,ALPHA
from qwen_ner.run import forward,save_scores,step,LR,SEED
from qwen_ner.evidence import publish


@torch.no_grad()
def predict(model,rows,docs,tok,args):
    # Preserve the exact original length buckets even when the prefix extends a row.
    model.eval()
    def stream():
        for group in batches(rows,budget=args.budget):
            values,_=forward(model,group,tok)
            yield from zip(group,values.cpu().numpy())
    arrays=restore(rows,docs,stream())
    decoded=segments(docs,arrays)
    with (args.out/"predictions.jsonl").open("xb") as f:
        for d,p in zip(docs,decoded):
            groups=[sorted(s) for s in p]
            r=dict(d,predicted_ner=groups,predicted_rel=[[] for _ in groups])
            f.write((json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n").encode())
    return arrays


def train(model,rows,targets,tok,budget):
    opt=torch.optim.AdamW([dict(params=[p for p in m.parameters() if p.requires_grad],lr=lr)
                           for m,lr in zip((model.encoder,model.head),LR)],
                          weight_decay=.01,eps=1.e-8,foreach=True)
    count=len(batches(rows,budget=budget))
    schedule=get_linear_schedule_with_warmup(opt,round(.1*3*count),3*count)
    for epoch in range(1,4):
        losses=[]
        for i,batch in enumerate(batches(rows,True,budget),1):
            value,norm=step(model,opt,batch,tok,targets,i==1 and epoch==1)
            losses.append(value)
            schedule.step()
        assert len(losses)==count
        print(epoch,count,float(np.mean(losses)),flush=True)
    return count


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["full","fold","validation","evaluation"])
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--fold",type=int,choices=range(4))
    p.add_argument("--train",type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--expected-sha")
    p.add_argument("--expected-projection")
    a=p.parse_args()
    assert __debug__ and torch.cuda.is_available()
    assets=json.loads(LOCK.read_bytes())
    assert assets["revision"]==REV
    for k,s in assets["files"].items():
        assert sha(a.base/k)==s["sha256"],k
    a.budget=4096
    if a.mode=="evaluation":
        assert a.expected_sha and a.expected_projection
    else:
        assert a.expected_sha is None and a.expected_projection is None
    files=json.loads((a.data/"inputs.json").read_bytes())
    assert files["groups"]==sha(a.data/"groups.json")==GROUP and files["train"]==TRAIN
    if a.mode=="evaluation":
        assert files["source_sha256"]==a.expected_sha and files["evaluation"]==a.expected_projection
    def get(name):
        path=a.data/(name+".jsonl")
        assert sha(path)==files[name]
        return read(path)
    a.out.mkdir(exist_ok=False,parents=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    test_loss()
    tok=Words(a.base)
    cfg=dict(model=REPO,revision=REV,assets_sha256=sha(LOCK),seed=SEED,epochs=3,selection="fixed_epoch_3",
             context_variant="intro96_same_document",prefix_budget=96,batch_key="unprefixed",
             targets=["q_proj","v_proj"],attention="sdpa",labels=LABELS,tags=["O","B","I","L","U"],lanes=2,rank=RANK,alpha=ALPHA,budget=a.budget,
             threshold=0,lr=LR,clip=1,warmup=.1,weight_decay=.01,gamma=1,background=.25,
             train_sha256=TRAIN,groups_sha256=GROUP,torch=torch.__version__,transformers=transformers.__version__)
    if a.mode in ("full","fold"):
        assert a.model is None
        if a.mode=="full":
            assert a.train and sha(a.train)==TRAIN and a.fold is None
            tr=read(a.train)
            docs=get("validation")
            disconnected(tr,docs)
            assert len(tr)==80 and len(docs)==10
        else:
            assert a.fold is not None
            tr=get("train"+str(a.fold))
            docs=get("held"+str(a.fold))
            g=json.loads((a.data/"groups.json").read_bytes())
            assert len(tr)==60 and [d["doc_id"] for d in docs]==g[a.fold]
            assert {r["doc_id"] for r in tr}==set().union(*map(set,g))-set(g[a.fold])
            disconnected(tr,docs)
        assert all(set(d)=={"doc_id","sentences"} for d in docs)
        if a.mode=="fold":
            assert a.train and sha(a.train)==TRAIN
            from token_ner.folds import split
            expected,held=split(read(a.train),g,a.fold)
            assert tr==expected and docs==held
        rows,stats=pack(tr,tok)
        targets,checks=audit(tr,rows)
        model=Recognizer(a.base,"sdpa").cuda()
        steps=train(model,rows,targets,tok,a.budget)
        cfg.update(provenance(tr,docs))
        cfg.update(train_stats=dict(stats,**checks),params=model.check_trainable(),steps_per_epoch=steps,
                   train_docs_sha256=digest(tr),training_by_doc={d["doc_id"]:digest(d["sentences"]) for d in tr})
        if a.mode=="full":
            assert steps==347 and checks["supervised"]==551842 and checks["roundtrip"]==49389
            save_file(model.delta(),str(a.out/"adapter.safetensors"),metadata={"epoch":"3","revision":REV})
            cfg.update(checkpoint_sha256=sha(a.out/"adapter.safetensors"),fold="full")
            (a.out/"trained.json").write_bytes((json.dumps(cfg,indent=2)+"\n").encode())
            return
        cfg["fold"]=a.fold
    else:
        assert a.train is None and a.model and a.fold is None
        docs=get(a.mode)
        assert all(set(d)=={"doc_id","sentences"} for d in docs)
        cfg0=json.loads((a.model/"trained.json").read_bytes())
        assert cfg0["fold"]=="full" and cfg0["checkpoint_sha256"]==sha(a.model/"adapter.safetensors")
        for key in set(cfg)-{"torch","transformers"}:
            assert cfg0[key]==json.loads(json.dumps(cfg[key])),key
        assert len(cfg0["training_ids"])==len(set(cfg0["training_ids"]))==80
        assert set(cfg0["training_by_doc"])==set(cfg0["training_ids"])
        assert len(cfg0["scoring_ids"])==10 and set(cfg0["scoring_ids"])==set(cfg0["by_doc_tokens_sha256"])
        assert not set(cfg0["training_ids"])&set(cfg0["scoring_ids"])
        assert len({digest(d["sentences"]) for d in docs})==len({d["doc_id"] for d in docs})==len(docs)
        if a.mode=="evaluation":
            assert len(docs)==20 and sum(len(d['sentences']) for d in docs)==3966
            assert sum(len(s) for d in docs for s in d['sentences'])==107309
            assert not set(cfg0["scoring_ids"])&{d["doc_id"] for d in docs}
            assert not set(cfg0["by_doc_tokens_sha256"].values())&{digest(d["sentences"]) for d in docs}
        else:
            assert digest(docs)==cfg0["scoring_tokens_sha256"]
        assert not set(cfg0["training_ids"])&{d["doc_id"] for d in docs}
        assert not set(cfg0["training_by_doc"].values())&{digest(d["sentences"]) for d in docs}
        cfg.update(cfg0)
        cfg.update(validation_ids=cfg0["scoring_ids"],validation_tokens_sha256=cfg0["scoring_tokens_sha256"])
        cfg.update(fold=a.mode,scoring_ids=[d["doc_id"] for d in docs],scoring_tokens_sha256=digest(docs),
                   by_doc_tokens_sha256={d["doc_id"]:digest(d["sentences"]) for d in docs})
        model=Recognizer(a.base,"sdpa").cuda()
        model.load_delta(load_file(str(a.model/"adapter.safetensors"),device="cpu"))
    va,stats=pack(docs,tok)
    assert sum(map(lambda r:len(r.first),va))==sum(len(s) for d in docs for s in d["sentences"])
    arrays=predict(model,va,docs,tok,a)
    save_scores(a.out/"predictions.npz",arrays)
    cfg.update(score_stats=stats,full_sha256=sha(a.out/"predictions.npz"),
               prediction_sha256=sha(a.out/"predictions.jsonl"))
    if a.mode=="evaluation":
        cfg.update(raw_sha256=files["source_sha256"],input_sha256=files["evaluation"])
    (a.out/"config.json").write_bytes((json.dumps(cfg,indent=2)+"\n").encode())
    publish(a.out)


if __name__=="__main__":
    main()
