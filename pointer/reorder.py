"""Apply pointer evidence to the neural overlap vote at its original per-paper budget."""
import argparse,math,sys,tempfile
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'neighbor'))
from vote import guard,identity,require,w,rank,combine

def rescore(c, score, spans):
    require(c.ndim==spans.ndim==2 and c.shape[1]==spans.shape[1]==5,"Wrong coordinate format")
    require(score.shape==(len(c),) and score.dtype==np.float64 and np.all((score>=0)&(score<=1)), "Invalid score")
    cells=defaultdict(list)
    for d,s,l,r,t in spans.tolist():
        cells[d,s,t].append((l,r))
    ok=np.asarray([any(x<=r and y>=l for x,y in cells[d,s,t]) for d,s,l,r,t in c.tolist()],dtype=bool)
    pr=score.copy()
    odds=score[ok]*math.exp(.50)
    pr[ok]=odds/(1.-score[ok]+odds)
    return pr

def load(pointer, blind, docs, cfg):
    rec=w.load_json(pointer/'pointer.json')
    require(rec['blind_file']==w.sha(blind) and rec['train_file']==cfg['train_sha256'], "Incompatible projections")
    path=pointer/'pred.npy'
    require(w.sha(path)==rec['spans'], "Changed span file")
    spans=np.load(path,allow_pickle=False)
    require(spans.ndim==2 and spans.dtype.str=='<i4' and spans.shape[1]==5, "Invalid pointer coordinates")
    require(len({tuple(row) for row in spans.tolist()})==len(spans), "Duplicate pointer entries")
    bounds=[np.cumsum([0]+list(map(len,doc['sentences']))) for doc in docs]
    for d,s,a,b,t in spans.tolist():
        require(0<=d<len(docs) and 0<=s<len(bounds[d])-1 and 0<=t<len(w.LABELS), "Invalid index")
        require(bounds[d][s]<=a<=b<bounds[d][s+1], "Span outside sentence")
    return spans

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
    mask = rank.select(c, baseline, rescore(c, score, spans))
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
