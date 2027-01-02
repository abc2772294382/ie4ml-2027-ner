"""Generate blind NER predictions with four-model agreement on isolated edits."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.special import logit

ROOT = Path(__file__).resolve().parents[1]
for name in ("pointer", "quota", "tail"):
    sys.path.insert(0, str(ROOT / name))
from decide import select
from merge import read_spans, supplement
from reorder import combine, guard, identity, load, rank, require, rescore, w
from learn import example
import edge


def typed(path, cutoff):
    with np.load(path, allow_pickle=False) as z:
        i, t = np.where(z["scores"] >= cutoff)
        return set(map(tuple, np.column_stack((z["coords"][i], t)).tolist()))


def channels(docs, intro, scale8):
    lengths, index = w.average.metadata(docs)
    labels = tuple(w.LABELS)
    a, b = [w.average.read(folder, index["doc_ids"].tolist(), w.average.digest(docs),
                           lengths, index, labels) for folder in (intro, scale8)]

    def decode(x, penalty):
        seq = w.segments(docs, np.split(x, index["doc_starts"][1:]), penalty)
        return {(i, s, l, r, labels.index(k)) for i, rows in enumerate(seq)
                for s, spans in enumerate(rows) for l, r, k in spans}

    return {key: decode(x, 0.) & decode(x, .5)
            for key, x in (("q4", a), ("q8", b), ("mean", w.average.average(a, b)))}


def render(docs, cells):
    coords = np.asarray(sorted(cells), dtype=np.int32).reshape(-1, 5)
    buf = w.Buffer()
    w.dump_predictions(buf, docs, coords, np.ones(len(coords), bool))
    return buf.getvalue()


def prior_scores(points, raw, first):
    """Use the same sequence of operations as the training export at the cutoff."""
    require(np.all((raw > 0) & (raw < 1)), "Expected finite raw log odds")
    coverage = defaultdict(set)
    for d, s, l, r, k in first.tolist():
        coverage[d, s, k].update(range(l, r + 1))
    supported = np.asarray([not coverage[d, s, k].isdisjoint(range(l, r + 1))
                            for d, s, l, r, k in points.tolist()], dtype=bool)
    return logit(raw) + .5 * supported


def generate(blind, gp, span, intro, scale8, reference, binding, params, pointer, last, model, scratch):
    models = json.loads(model.read_bytes())
    require(len(models) == 4 and all(len(m["coef"]) == 28 and np.isfinite(m["coef"]).all()
                                    and 0 < m["break_even"] < .5 for m in models), "Calibration")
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
    for d in range(len(docs)):
        ix = c[:, 0] == d
        ev = {k: [p[1:] for p in rows if p[0] == d] for k, rows in evidence.items()}
        rec = example(c[ix, 1:].tolist(), score[ix].tolist(), keep[ix].tolist(), ev)
        require(rec["g"] == {p[1:] for p in base_cells if p[0] == d}, "Agreement mismatch")
        final.update((d, *q) for q in edge.predict(rec, models)["final"])
    return render(docs, final), render(docs, base_cells)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with checks enabled")
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("blind", "gp", "span", "intro", "scale8", "reference", "binding", "params",
                 "pointer", "last", "model", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = vars(p.parse_args())
    output = args.pop("out")
    data, _ = generate(**args, scratch=output.parent)
    with output.open("xb") as f:
        f.write(data)
