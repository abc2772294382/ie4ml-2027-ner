"""DeBERTa-v3-large encoder control. Training and GP math reused from the original run."""
import argparse
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn
import transformers
from transformers import DebertaV2Model

from ..packing import LABELS, WIDTH, batches, pack
from ..model import GlobalPointer, test_loss
from ..run import forward, guard, log, predict, read, sha, smoke, timer, train
from .tokenization import Words


class DebertaPointer(GlobalPointer):
    def __init__(self, base, dim=64):
        nn.Module.__init__(self)
        self.encoder, info = DebertaV2Model.from_pretrained(
            base, attn_implementation="eager", local_files_only=True, output_loading_info=True,
            weights_only=True, use_safetensors=False)
        print(json.dumps(dict(event="encoder_keys", info=info), default=str), flush=True)
        if info["missing_keys"] or info["mismatched_keys"] or info.get("error_msgs"):
            raise ValueError("incomplete encoder load")
        cfg = self.encoder.config
        assert (cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size) == (1024, 24, 128100)
        self.dim = dim
        self.dropout = nn.Dropout(0.1)
        self.query = nn.Linear(cfg.hidden_size, len(LABELS)*dim)
        self.key = nn.Linear(cfg.hidden_size, len(LABELS)*dim)
        phase = torch.arange(512)[:, None] * (10000. ** (-torch.arange(0, dim, 2)/dim))
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)


@torch.no_grad()
def dump_logits(model, rows, args):
    guard()
    coords, scores = [], []
    model.eval()
    t = timer()
    for batch in batches(rows, args.batch):
        raw, _, _ = forward(model, batch, args)
        arr = raw.cpu().numpy()
        for j, row in enumerate(batch):
            a, b = np.where(row.valid)
            coords.append(np.stack([np.full_like(a, row.doc), row.sentence[a],
                                    a+row.offset, b+row.offset], axis=1).astype(np.int32))
            scores.append(arr[j, :, :, :][:, a, b].T.copy())
    x, z = np.concatenate(coords), np.concatenate(scores)
    assert np.isfinite(z).all() and len(x) == sum(r.valid.sum() for r in rows)
    dest = args.out/"logits.npz"
    np.savez_compressed(dest, loc=x, logits=z, labels=np.array(LABELS))
    log("logits", seconds=timer()-t, shape=z.shape, sha256=sha(dest), bytes=dest.stat().st_size)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["audit", "smoke", "train", "predict"])
    p.add_argument("--base", type=Path, default=Path("base"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", type=Path, default=Path("train.jsonl"))
    p.add_argument("--input", type=Path, default=Path("blind.jsonl"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--seed", type=int, default=45)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--encoder-lr", type=float, default=8e-6)
    p.add_argument("--head-lr", type=float, default=5e-4)
    p.add_argument("--interactive", action="store_true")
    args = p.parse_args()
    assert __debug__ and torch.cuda.device_count() == 1
    guard()
    args.out.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    begin = timer()
    tok = Words(args.base)
    args.pad = tok.pad_token_id
    meta = dict(vars(args), torch=torch.__version__, transformers=transformers.__version__,
                labels=LABELS, width=WIDTH, precision="bf16 autocast", threshold=0.,
                python=sys.version, device=torch.cuda.get_device_name(), cmd=sys.argv[1:],
                encoder="microsoft/deberta-v3-large", revision="64a8c8eab3e352a784c658aef62be1662607476f")
    (args.out/"config.json").write_text(json.dumps(meta, default=str, indent=2)+"\n")
    log("begin", mode=args.mode, seed=args.seed)
    test_loss("cuda")
    log("objective_ok")
    if args.mode != "predict":
        docs = read(args.train, True)
        if args.mode == "audit":
            tok.audit(docs, "train")
        tr, stats = pack(docs, tok, training=True)
        assert (len(docs), stats["sentences"], stats["raw"], stats["roundtrip"],
                stats["negative_sentences"], stats["candidates"]) == (80, 20756, 49390, 49389, 5026, 9830631)
        log("train_data", steps=len(batches(tr, args.batch)), **stats)
    if args.mode != "smoke":
        blind = read(args.input)
        if args.mode != "predict":
            assert len(blind) == 10 and not ({d["doc_id"] for d in blind} & {d["doc_id"] for d in docs})
        if args.mode == "audit":
            tok.audit(blind, "blind")
        va, stats = pack(blind, tok)
        log("blind_data", **stats)
    if args.mode == "audit":
        assert stats["candidates"] == 1324110
        log("audit_pass", seconds=timer()-begin)
        return
    model = DebertaPointer(args.base).to("cuda")
    log("ready", parameters=sum(p.numel() for p in model.parameters()), seconds=timer()-begin)
    if args.mode == "predict":
        model.load_state_dict(load_file(str(args.checkpoint), device="cpu"), strict=True)
        log("loaded", sha256=sha(args.checkpoint))
        predict(model, blind, va, args, args.out/"predictions.jsonl", candidates=True)
        dump_logits(model, va, args)
    else:
        opt = torch.optim.AdamW([
            dict(params=model.encoder.parameters(), lr=args.encoder_lr),
            dict(params=[p for k, p in model.named_parameters() if not k.startswith("encoder.")],
                 lr=args.head_lr)], weight_decay=.01, eps=1e-8, foreach=True)
        if args.mode == "smoke":
            smoke(model, opt, tr, args)
        else:
            train(model, opt, tr, blind, va, args)
    log("done", seconds=timer()-begin)


if __name__ == "__main__":
    main()
