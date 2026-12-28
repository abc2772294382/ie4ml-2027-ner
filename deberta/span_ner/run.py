"""Offline GP training, smoke and replay. No validation targets in this process."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
import transformers
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .packing import LABELS, WIDTH, batches, collate, pack
from .model import GlobalPointer, objective, test_loss


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def guard():
    if os.getenv("SPAN_STORAGE"):
        line = subprocess.check_output(["df", "-B1", "--output=avail", os.environ["SPAN_STORAGE"]])
        free = int(line.splitlines()[-1])
        print("df -B1", os.environ["SPAN_STORAGE"], free, flush=True)
        if free < int(os.environ["SPAN_MIN_BYTES"])+2**30:
            raise RuntimeError("disk margin exceeded")


def read(path, train=False):
    docs = [json.loads(line) for line in path.read_bytes().splitlines()]
    if not train and any(set(d) != {"sentences", "doc_id"} for d in docs):
        raise ValueError("provide ID and sentences only")
    if len({d["doc_id"] for d in docs}) != len(docs):
        raise ValueError("duplicate document")
    return docs


def log(event, **values):
    torch.cuda.synchronize()
    print(json.dumps(dict(event=event, time=time.strftime("%FT%T%z"),
                          peak_MiB=round(torch.cuda.max_memory_allocated()/2**20, 2),
                          reserved_MiB=round(torch.cuda.max_memory_reserved()/2**20, 2),
                          **values), allow_nan=False), flush=True)


def timer():
    torch.cuda.synchronize()
    return time.perf_counter()


def forward(model, rows, config):
    ids, mask, first, last, valid, gold = [
        torch.from_numpy(x).to("cuda") for x in collate(rows, config.pad)]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        scores = model(ids, mask, first, last)
    return scores, valid, gold


@torch.no_grad()
def decode(model, packs, config, floor):
    model.eval()
    for rows in batches(packs, config.batch):
        scores, valid, _ = forward(model, rows, config)
        x = scores.masked_fill(~valid, -1.e12).cpu().numpy()
        if not np.isfinite(x).all():
            raise ValueError("nonfinite logit")
        for n, k, i, j in zip(*np.where(x > floor)):
            loc = rows[n].decode(int(i), int(j), int(k))
            yield loc, float(x[n, k, i, j])


def predict(model, docs, rows, config, filename, candidates=False):
    guard()
    start = timer()
    output = [dict(doc_id=d["doc_id"], sentences=d["sentences"],
                   predicted_ner=[[] for _ in d["sentences"]],
                   predicted_rel=[[] for _ in d["sentences"]]) for d in docs]
    extra = config.out/"candidates.jsonl.gz"
    count = kept = 0
    f = gzip.open(extra, "xt", encoding="utf-8") if candidates else None
    try:
        for (di, si, a, b, label), z in decode(model, rows, config, -6 if candidates else 0):
            if f:
                f.write(json.dumps([docs[di]["doc_id"], si, a, b, label, z])+"\n")
                kept += 1
            if z > 0:
                output[di]["predicted_ner"][si].append((a, b, label))
                count += 1
    finally:
        if f:
            f.close()
    with filename.open("x", encoding="utf-8", newline="\n") as out:
        for d in output:
            for spans in d["predicted_ner"]:
                assert len(spans) == len(set(spans))
                spans.sort()
            out.write(json.dumps(d, ensure_ascii=False, separators=(",", ":"))+"\n")
    log("prediction", seconds=timer()-start, predicted=count, candidates=kept,
        name=filename.name, sha256=sha(filename), candidate_hash=sha(extra) if f else None)


def step(model, opt, rows, config):
    model.train()
    opt.zero_grad(set_to_none=True)
    loss = objective(*forward(model, rows, config))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    if not math.isfinite(loss.item()):
        raise RuntimeError("nonfinite loss")
    opt.step()
    return loss.item(), float(norm.item())


def smoke(model, opt, rows, config):
    group = max((g for g in batches(rows, config.batch) if len(g) == config.batch),
                key=lambda g: sum(len(x.gold) for x in g) > 100)
    target = {r.decode(i, j, k) for r in group for k, i, j in r.gold}
    words = sum(len(r.pieces) for r in group)
    costs = []
    log("smoke_batch", packs=len(group), pieces=words, positives=len(target),
        candidates=sum(int(r.valid.sum()) for r in group), shape=collate(group)[0].shape)
    for n in range(1, 61):
        t = timer()
        loss, grad = step(model, opt, group, config)
        costs.append(timer()-t)
        if n == 1:
            initial = loss
        if n == 1 or n % 10 == 0:
            pred = {x for x, _ in decode(model, group, config, 0)}
            tp = len(pred & target)
            f1 = 2*tp/(len(pred)+len(target))
            log("overfit", step=n, loss=loss, gradient=grad, tp=tp, predicted=len(pred),
                exact_f1=f1, seconds=costs[-1])
            if n >= 10 and f1 >= .90 and loss < initial/2:
                warm = float(np.median(costs[2:]))
                log("smoke_ok", median_seconds=warm, pieces_per_second=words/warm,
                    train_seconds_estimate=warm*len(batches(rows, config.batch))*config.epochs)
                return
    raise RuntimeError("smoke failed")


def train(model, opt, train_rows, docs, val_rows, config):
    count = len(batches(train_rows, config.batch))
    steps = count*config.epochs
    scheduler = get_linear_schedule_with_warmup(opt, round(.1*steps), steps)
    for ep in range(1, config.epochs+1):
        losses = []
        start = timer()
        for i, batch in enumerate(batches(train_rows, config.batch, True), 1):
            loss, grad = step(model, opt, batch, config)
            scheduler.step()
            losses.append(loss)
            if i == 1 or i % 50 == 0 or i == count:
                log("step", epoch=ep, step=i, seconds=timer()-start,
                    mean_loss=float(np.mean(losses)), loss=loss, gradient=grad,
                    lr=scheduler.get_last_lr())
        assert len(losses) == count
        guard()
        checkpoint = config.out/f"epoch{ep}.safetensors"
        save_file(model.state_dict(), str(checkpoint),
                  metadata={"labels": json.dumps(LABELS), "seed": str(config.seed), "epoch": str(ep)})
        log("checkpoint", epoch=ep, sha256=sha(checkpoint))
        predict(model, docs, val_rows, config, config.out/f"epoch{ep}.jsonl")
        if config.interactive:
            log("select", epoch=ep)
            action = sys.stdin.readline().strip()
            if action == "stop":
                break
            if action != "next":
                raise RuntimeError("selection channel interrupted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "train", "predict"])
    parser.add_argument("--base", type=Path, default=Path("base"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("train.jsonl"))
    parser.add_argument("--input", type=Path, default=Path("blind.jsonl"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--encoder-lr", type=float, default=3e-5)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--interactive", action="store_true")
    config = parser.parse_args()
    if not __debug__ or torch.cuda.device_count() != 1:
        raise RuntimeError("require assertions and one visible accelerator")
    guard()
    config.out.mkdir(parents=True, exist_ok=False)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    begin = timer()
    tok = AutoTokenizer.from_pretrained(config.base, do_lower_case=True, local_files_only=True)
    config.pad = tok.pad_token_id
    meta = dict(vars(config), torch=torch.__version__, transformers=transformers.__version__,
                labels=LABELS, width=WIDTH, precision="bf16 autocast", threshold=0.,
                python=sys.version, device=torch.cuda.get_device_name(), cmd=sys.argv[1:])
    (config.out/"config.json").write_text(json.dumps(meta, default=str, indent=2)+"\n")
    log("begin", mode=config.mode, seed=config.seed)
    test_loss("cuda")
    log("objective_ok")
    if config.mode != "predict":
        docs = read(config.train, True)
        tr, stats = pack(docs, tok, training=True)
        assert (len(docs), stats["sentences"], stats["raw"], stats["roundtrip"],
                stats["negative_sentences"]) == (80, 20756, 49390, 49389, 5026)
        log("train_data", steps=len(batches(tr, config.batch)), **stats)
    if config.mode != "smoke":
        blind = read(config.input)
        if config.mode == "train":
            assert len(blind) == 10 and not ({d["doc_id"] for d in blind} & {d["doc_id"] for d in docs})
        va, stats = pack(blind, tok)
        log("blind_data", **stats)
    model = GlobalPointer(config.base).to("cuda")
    log("ready", parameters=sum(p.numel() for p in model.parameters()), seconds=timer()-begin)
    if config.mode == "predict":
        model.load_state_dict(load_file(str(config.checkpoint), device="cpu"), strict=True)
        log("loaded", sha256=sha(config.checkpoint))
        predict(model, blind, va, config, config.out/"predictions.jsonl", candidates=True)
    else:
        opt = torch.optim.AdamW([
            dict(params=model.encoder.parameters(), lr=config.encoder_lr),
            dict(params=[p for k, p in model.named_parameters() if not k.startswith("encoder.")],
                 lr=config.head_lr)], weight_decay=.01, eps=1e-8, foreach=True)
        if config.mode == "smoke":
            smoke(model, opt, tr, config)
        else:
            train(model, opt, tr, blind, va, config)
    log("done", seconds=timer()-begin)


if __name__ == "__main__":
    main()
