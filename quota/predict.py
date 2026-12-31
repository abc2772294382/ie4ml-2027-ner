"""Predict with the pointer ranking and calibrated counts. No fitting on blind data."""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
from decide import BASE_CUTOFF, select

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pointer"))
from reorder import combine, guard, identity, load, rank, require, rescore, w


def predict(blind, gp, span, intro, scale8, reference, binding, params, pointer, out):
    base = reference / "parameters.json"
    cfg, bound, fitted = map(w.load_json, (base, binding, params / "model.json"))
    require(fitted["bound"] == bound and fitted["code"] == identity(), "Changed reranker")
    guard.check(bound, base, intro, scale8, "seven")
    require(cfg["implementation"] == w.implementation(), "Wrong base implementation")
    require(tuple(cfg["fields"]) == w.FIELDS and cfg["threshold"] == w.THRESHOLD, "Wrong schema")
    docs = w.lines(blind)
    a, b = w.alignment(docs, intro, scale8, cfg["training_ids"], cfg["train_sha256"])
    require(a["fold"] == b["fold"] and a["fold"] in ("evaluation", "validation"), "Wrong split")
    require(a["train_docs_sha256"] == cfg["train_docs_sha256"], "Wrong source")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tables = []
        for name, path in (("gp", gp), ("span", span)):
            w.complete(docs, path, name == "gp")
            dest = Path(tmp) / (name + ".npz")
            w.compact(path, docs, dest, name)
            tables.append(dest)
        x, c, _ = w.features(docs, *tables, intro, scale8, tmp)
    baseline = w.probabilities(x, cfg["model"])[:, 2]
    state = params / "state.npz"
    require(w.sha(state) == fitted["state"], "Different network parameters")
    with np.load(state, allow_pickle=False) as f:
        coefs = {k: f[k] for k in f.files}
    z = rank.expand(c, x)
    score = combine(z, c, fitted["model"], coefs)
    spans = load(pointer, blind, docs, cfg)
    require(w.THRESHOLD == BASE_CUTOFF, "Unexpected reference threshold")
    mask = select(c, baseline, rescore(c, score, spans))
    buf = w.Buffer()
    w.dump_predictions(buf, docs, c, mask)
    with out.open("xb") as f:
        f.write(buf.getvalue())


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('blind','gp','span','intro','scale8','reference','binding','params','pointer','out'):
        p.add_argument('--'+flag,type=Path,required=True)
    predict(**vars(p.parse_args()))
