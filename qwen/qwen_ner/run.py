"""Offline training and replay. All evaluation data entering this process are unlabeled."""
import argparse
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch
import transformers
from safetensors.torch import load_file,save_file
from transformers import get_linear_schedule_with_warmup

from token_ner.model import objective,test_loss
from token_ner.tags import collate,owned,restore,segments,LABELS
from .packing import Words,audit,batches,pack
from .model import Recognizer,RANK,ALPHA
from .assets import REPO,REV,LOCK,sha

SEED = 45
LR = (1.5e-4,8.e-4)
START = time.monotonic()


def timer():
    torch.cuda.synchronize()
    return time.monotonic()


def log(event,**kw):
    now = timer()
    peak = torch.cuda.max_memory_allocated()/2**20
    reserved = torch.cuda.max_memory_reserved()/2**20
    print(json.dumps(dict(event=event,time=time.strftime("%FT%T%z"),elapsed=round(now-START,2),
                          peak_MiB=round(peak,2),reserved_MiB=round(reserved,2),**kw),
                     allow_nan=False),flush=True)
    if not np.isfinite(peak):
        raise RuntimeError("invalid device measurement")


def space():
    free = shutil.disk_usage(".").free
    return free


def forward(model,group,tok,targets=None):
    ids,mask,f,l,y = collate(group,tok.pad,targets)
    assert np.all(mask.flatten()[l]==1) and np.all(mask.flatten()[f]==1)
    x,a,b = (torch.as_tensor(t,device="cuda") for t in (ids,f,l))
    return model(x,a,b),torch.as_tensor(y,device="cuda")


def step(model,opt,group,tok,targets,check=False):
    model.train()
    opt.zero_grad(set_to_none=True)
    loss = objective(*forward(model,group,tok,targets))
    loss.backward()
    params = [p for p in model.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    if check:
        assert all((p.grad is not None)==p.requires_grad for p in model.parameters())
        assert all(p.grad.abs().sum().item()>0 for n,p in model.named_parameters()
                   if p.requires_grad and n.endswith(".b"))
        log("gradient_check",tensors=len(params),norm=norm.item(),frozen_gradients=0)
    opt.step()
    value = loss.item()
    assert np.isfinite(value)
    return value,norm.item()


@torch.no_grad()
def predict(model,rows,docs,tok,args,stem):
    t = timer()
    model.eval()
    def scores():
        for group in batches(rows,budget=args.budget):
            z,_ = forward(model,group,tok)
            yield from zip(group,z.cpu().numpy())
    arrays = restore(rows,docs,scores())
    decoded = segments(docs,arrays)
    result = args.out/(stem+".jsonl")
    space()
    count = 0
    with result.open("xb") as f:
        for doc,pred in zip(docs,decoded):
            groups = [sorted(g) for g in pred]
            count += sum(map(len,groups))
            item = dict(doc,predicted_ner=groups,predicted_rel=[[] for g in groups])
            f.write((json.dumps(item,ensure_ascii=False,separators=(",",":"))+"\n").encode())
    log("prediction",file=result.name,seconds=timer()-t,predicted=count,sha256=sha(result))
    return arrays


def save_scores(path,arrays):
    space()
    np.savez_compressed(path,logits=np.concatenate(arrays),labels=np.asarray(LABELS),
                        tags=np.asarray(["O","B","I","L","U"]),lengths=np.asarray(list(map(len,arrays))))
    log("scores",file=path.name,sha256=sha(path),bytes=path.stat().st_size)
