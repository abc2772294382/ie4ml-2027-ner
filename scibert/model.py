"""SciBERT boundary and width classifier. Local files only."""
import json
import os
import random

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from transformers import (AutoTokenizer, BertConfig, BertModel,
                          get_linear_schedule_with_warmup)
from transformers.utils import logging
from safetensors import safe_open
from safetensors.torch import save_file, load_file

from recipe import CLASSES, CUTOFF, EPOCH, GRID, REFERENCE_CHECKPOINT, SEED, dump, require, sha

logging.set_verbosity_error()
logging.disable_progress_bar()
torch.set_num_threads(4)


def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def tokenizer_for(base):
    config = BertConfig.from_pretrained(base, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(base, config=config, use_fast=True,
                                              do_lower_case=True, local_files_only=True)
    require(tokenizer.is_fast, "fast word alignment required")
    return tokenizer


WIDTH=12
LIMIT=192
BATCH=16
EPOCHS=3
THRESHOLD=.50

def pack(docs, tokenizer):
    """Whole sentences packed once within a paper. No spans cross a sentence."""
    rows=[]
    def append(ids,blocks,targets,locations):
        if not blocks:return
        rows.append((np.array(ids+[tokenizer.sep_token_id],dtype=np.int64),
                     np.concatenate(blocks),np.concatenate(targets),locations))
    unseen=0
    for di,d in enumerate(docs):
        ids,blocks,targets,locs=[tokenizer.cls_token_id],[],[],[]
        offset=0
        for si,s in enumerate(d['sentences']):
            assert s
            enc=tokenizer(s,add_special_tokens=False,is_split_into_words=True)
            token_ids=enc['input_ids']
            alignment=enc.word_ids()
            if len(set(alignment))!=len(s):
                lost=set(range(len(s)))-set(alignment)
                unseen+=len(lost)
                enc=tokenizer(['.' if i in lost else w for i,w in enumerate(s)],add_special_tokens=False,is_split_into_words=True)
                token_ids,alignment=enc['input_ids'],enc.word_ids()
            assert set(alignment)==set(range(len(s))) and len(token_ids)<=510
            if len(ids)+len(token_ids)+1>LIMIT:
                append(ids,blocks,targets,locs)
                ids,blocks,targets,locs=[tokenizer.cls_token_id],[],[],[]
            boundaries=np.r_[0,np.flatnonzero(np.diff(alignment))+1,len(alignment)]+len(ids)
            a=np.repeat(np.arange(len(s)),WIDTH)
            width=np.tile(np.arange(WIDTH),len(s))
            ok=a+width<len(s)
            a,width=a[ok],width[ok]
            b=a+width
            spans=np.stack([boundaries[a],boundaries[b+1]-1,width,a+offset,b+offset],axis=1)
            y=np.zeros((len(a),len(CLASSES)),dtype=np.uint8)
            if 'ner' in d:
                idx=np.cumsum(np.r_[0,np.minimum(WIDTH,np.arange(len(s),0,-1))])
                for start,end,label in d['ner'][si]:
                    if end-start<WIDTH:
                        q=idx[start-offset]+end-start
                        assert list(spans[q,3:])==[start,end]
                        y[q,CLASSES.index(label)]=1
            locs.append((di,si,len(a)))
            ids.extend(token_ids)
            blocks.append(spans)
            targets.append(y)
            offset+=len(s)
        append(ids,blocks,targets,locs)
    assert sum(len(r[3]) for r in rows)==sum(len(d['sentences']) for d in docs)
    print('packs',len(rows),'longest',max(len(r[0]) for r in rows),'candidates',sum(len(r[1]) for r in rows),
          'distinct_labels',sum(int(r[2].sum()) for r in rows),'unaligned_replaced',unseen)
    return rows

def batches(rows,training):
    ids=list(range(len(rows)))
    if training:random.shuffle(ids)
    # Long outliers are batched separately. Most packs fit in LIMIT.
    for long in (False,True):
        group=[i for i in ids if (len(rows[i][0])>LIMIT)==long]
        for i in range(0,len(group),BATCH):yield [rows[j] for j in group[i:i+BATCH]]

def tensors(rows,device):
    length=max(LIMIT,max(len(r[0]) for r in rows))
    ids=np.zeros((len(rows),length),dtype=np.int64)
    mask=np.zeros_like(ids)
    x=[]
    for n,(tok,s,y,locs) in enumerate(rows):
        ids[n,:len(tok)]=tok
        mask[n,:len(tok)]=1
        x.append(s[:,:3]+np.array([n*length,n*length,0]))
    return [torch.from_numpy(arr).to(device) for arr in (ids,mask,np.concatenate(x),np.concatenate([r[2] for r in rows]))]

class SpanClassifier(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.encoder=BertModel.from_pretrained(base,local_files_only=True,add_pooling_layer=False,attn_implementation='eager')
        self.boundary=nn.Sequential(nn.Dropout(.1),nn.Linear(768,384),nn.GELU())
        self.width=nn.Embedding(WIDTH,32)
        self.head=nn.Sequential(nn.Linear(416,192),nn.GELU(),nn.LayerNorm(192),nn.Dropout(.15),nn.Linear(192,10))
        nn.init.constant_(self.head[-1].bias,-3.)
    def forward(self,ids,mask,spans):
        states=self.encoder(input_ids=ids,attention_mask=mask).last_hidden_state
        l,r=self.boundary(states.flatten(0,1)).chunk(2,dim=-1)
        # One binary logit per type so equal boundaries may carry several labels.
        return self.head(torch.cat([l[spans[:,0]],r[spans[:,1]],self.width(spans[:,2])],dim=-1)).float()

def objective(logits,y):
    y=y.float()
    ce=F.binary_cross_entropy_with_logits(logits,y,reduction='none')
    error=(y-logits.sigmoid()).abs()
    return (ce*error.square()*(.25+.5*y)).sum()/y.sum().clamp_min(1)

@torch.no_grad()
def predict(model,docs,rows,outfile):
    model.eval()
    for d in docs:d['predicted_ner']=[[] for _ in d['sentences']]
    for batch in batches(rows,False):
        ids,mask,spans,_=tensors(batch,model.encoder.device)
        with torch.autocast(model.encoder.device.type,dtype=torch.bfloat16):
            scores=model(ids,mask,spans).sigmoid().cpu().numpy()
        assert np.isfinite(scores).all()
        start=0
        for _,items,_,locs in batch:
            pos=0
            for di,si,n in locs:
                rr,cc=np.where(scores[start:start+n]>=THRESHOLD)
                docs[di]['predicted_ner'][si]=[[int(items[pos+j,3]),int(items[pos+j,4]),CLASSES[k]] for j,k in zip(rr,cc)]
                pos+=n
                start+=n
        assert start==len(scores)
    dump(docs,outfile)
    return sum(len(es) for d in docs for es in d['predicted_ner'])


def train(args, train_docs, val):
    seed()
    out = args.out
    out.mkdir()
    tokenizer = tokenizer_for(args.base)
    model = SpanClassifier(args.base).to(args.device)
    tr = pack(train_docs, tokenizer)
    require(sum(int(r[2].sum()) for r in tr) == 49288, "unexpected training targets")
    va = pack(val, tokenizer)
    nsteps = sum(1 for _ in batches(tr, False))
    require(nsteps == 221, "unexpected number of batches")
    groups=[dict(params=model.encoder.parameters(),lr=3e-5),
            dict(params=[p for k,p in model.named_parameters() if not k.startswith('encoder.')],lr=5e-4)]
    optimizer=torch.optim.AdamW(groups,weight_decay=.01,eps=1e-8,foreach=True)
    sched=get_linear_schedule_with_warmup(optimizer,round(.1*nsteps*EPOCHS),nsteps*EPOCHS)
    for ep in range(1, EPOCHS + 1):
        model.train()
        for step, batch in enumerate(batches(tr, True), 1):
            optimizer.zero_grad(set_to_none=True)
            ids,mask,spans,y=tensors(batch,args.device)
            with torch.autocast(model.encoder.device.type,dtype=torch.bfloat16):
                logits=model(ids,mask,spans)
            loss=objective(logits,y)
            loss.backward()
            grad=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            sched.step()
            loss.item()  # Retain the original per-step scalar synchronization.
        require(step == nsteps, "incomplete epoch")
        dest = out / f"epoch{ep}.safetensors"
        require(not dest.exists(), "checkpoint exists")
        save_file(model.state_dict(), str(dest),
                  metadata={"labels": json.dumps(CLASSES), "epoch": str(ep), "seed": str(SEED)})
        count = predict(model, val, va, out / f"epoch{ep}.jsonl")
        print(json.dumps(dict(epoch=ep, steps=step, predicted=count)))


def infer(args, docs):
    seed()
    ck = sha(args.checkpoint)
    if args.reference:
        require(ck == REFERENCE_CHECKPOINT, "reference checkpoint mismatch")
    with safe_open(str(args.checkpoint), framework="pt", device="cpu") as weights:
        metadata = weights.metadata() or {}
        require(metadata.get("epoch") == str(EPOCH) and metadata.get("seed") == str(SEED)
                and json.loads(metadata.get("labels", "null")) == CLASSES,
                "unexpected checkpoint metadata")
    out = args.out
    out.mkdir()
    thresholds = GRID if args.action == "grid" else [CUTOFF]
    model=SpanClassifier(args.base).to(args.device)
    model.load_state_dict(load_file(str(args.checkpoint),device='cpu'))
    model.eval()
    rows=pack(docs,tokenizer_for(args.base))
    positions=[]
    values=[]
    with torch.no_grad():
        for batch in batches(rows,False):
            ids,mask,spans,_=tensors(batch,args.device)
            with torch.autocast(model.encoder.device.type,dtype=torch.bfloat16):
                scores=model(ids,mask,spans).sigmoid().cpu().numpy()
            assert np.isfinite(scores).all()
            values.append(scores)
            for _,items,_,locs in batch:
                pos=0
                for di,si,n in locs:
                    positions.append(np.column_stack([np.full(n,di),np.full(n,si),items[pos:pos+n,3:5]]))
                    pos+=n
                assert pos==len(items)
    coords=np.concatenate(positions).astype(np.int32)
    scores=np.concatenate(values)
    expected=sum(sum(min(WIDTH,len(s)-i) for i in range(len(s))) for d in docs for s in d['sentences'])
    assert scores.shape==(expected,len(CLASSES)) and coords.shape==(expected,4)
    for t in thresholds:
        for d in docs:d['predicted_ner']=[[] for _ in d['sentences']]
        rows,cols=np.where(scores>=t)
        for row,col in zip(rows,cols):
            i,j,a,b=coords[row]
            docs[i]['predicted_ner'][j].append([int(a),int(b),CLASSES[col]])
        fn = "predictions.jsonl" if args.action == "predict" else f"t{round(t*100)}.jsonl"
        dump(docs, out / fn)
        print(json.dumps(dict(threshold=t, predicted=len(rows), candidates=expected,
                              reference_checkpoint=(ck == REFERENCE_CHECKPOINT))))
