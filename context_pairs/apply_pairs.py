"""Apply a four-model joint correction to a blind evaluation projection."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import joint
from table import packet, vectors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "local"))
from apply_local import (channels, combine, guard, identity, load, prior_scores, rank,
                         read_spans, render, require, rescore, select, supplement, typed, w)


def generate(blind, gp, span, intro, scale8, reference, binding, params, pointer, last,
             model, scratch, encoding):
    fitted_pairs = json.loads(model.read_bytes())
    models = fitted_pairs["models"]
    margin = fitted_pairs["margin"]
    require(margin in joint.MARGINS and len(models) == 4, "Calibration")
    for m in models:
        require(np.shape(m["b"]) == (106, 5) and np.isfinite(m["b"]).all()
                and 0 < m["q"] <= .5, "Joint parameters")
    base = reference / "parameters.json"
    cfg, bound, fitted = map(w.load_json, (base, binding, params / "model.json"))
    require(fitted["bound"] == bound and fitted["code"] == identity(), "Changed reranker")
    guard.check(bound, base, intro, scale8, "seven")
    require(cfg["implementation"] == w.implementation(), "Changed base")
    require(tuple(cfg["fields"]) == w.FIELDS and cfg["threshold"] == w.THRESHOLD == .38, "Schema")
    docs = w.lines(blind)
    a, b = w.alignment(docs, intro, scale8, cfg["training_ids"], cfg["train_sha256"])
    require(a["fold"] == b["fold"] == "evaluation", "Expected blind evaluation inputs")
    require(a["train_docs_sha256"] == cfg["train_docs_sha256"], "Different training inputs")
    left = load(pointer, blind, docs, cfg)
    right, _ = read_spans(last, "end", w.sha(blind), cfg["train_sha256"])
    evidence = channels(docs, intro, scale8)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        tables = []
        for name, path in (("gp", gp), ("span", span)):
            w.complete(docs, path, name == "gp")
            dest = Path(tmp) / (name + ".npz")
            w.compact(path, docs, dest, name)
            tables.append(dest)
        x, c, _ = w.features(docs, *tables, intro, scale8, tmp)
        evidence.update(gp_high=typed(tables[0], 0.), span=typed(tables[1], .5),
                        span_floor=typed(tables[1], .25))
        require(typed(tables[0], -4.) | evidence["mean"] == set(map(tuple, c.tolist())), "Pool")
    baseline = w.probabilities(x, cfg["model"])[:, 2]
    state = params / "state.npz"
    require(w.sha(state) == fitted["state"], "Parameters")
    with np.load(state, allow_pickle=False) as f:
        weights = {k: f[k] for k in f.files}
    raw = combine(rank.expand(c, x), c, fitted["model"], weights)
    adjusted = rescore(c, raw, left)
    require(np.all((adjusted > 0) & (adjusted < 1)), "Expected finite log odds")
    score = prior_scores(c, raw, left)
    keep = select(c, baseline, adjusted)
    orig = set(map(tuple, c[keep].tolist()))
    base_cells = orig | set(supplement(orig, left.tolist(), right))
    evidence.update(first=set(map(tuple, left.tolist())), end=set(map(tuple, right)))
    limits = [np.cumsum([0] + list(map(len, d["sentences"]))) for d in docs]
    for i, s, l, r, k in right:
        require(i < len(docs) and s + 1 < len(limits[i]) and
                limits[i][s] <= l <= r < limits[i][s + 1], "Invalid end span")
    final = set()
    for d, doc in enumerate(docs):
        ix = c[:, 0] == d
        first = [p[1:] for p in evidence["first"] if p[0] == d]
        end = [p[1:] for p in evidence["end"] if p[0] == d]
        tab = packet(c[ix, 1:].tolist(), score[ix].tolist(), keep[ix].tolist(), first, end)
        words = doc["sentences"]
        rec = joint.features(tab, words, vectors(encoding, d, words))
        require(rec["g"] == {p[1:] for p in base_cells if p[0] == d}, "Agreement mismatch")
        ranked, _ = joint.decisions(rec, models)
        answer, _ = joint.decode(rec, ranked, margin)
        final.update((d, *q) for q in answer)
    return render(docs, final), render(docs, base_cells)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with checks enabled")
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("blind", "gp", "span", "intro", "scale8", "reference", "binding", "params",
                 "pointer", "last", "model", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--vectors", type=Path, required=True, dest="encoding")
    args = vars(p.parse_args())
    output = args.pop("out")
    data, _ = generate(**args, scratch=output.parent)
    with output.open("xb") as f:
        f.write(data)
