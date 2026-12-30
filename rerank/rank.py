"""Train on four out-of-fold exports or rerank a verified blind projection."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mix_adapt"))
import guard
from guard import w, require
import numpy as np


def expand(c, x):
    """Split intersecting same-label neighbors by original proposal order."""
    require(x.dtype == np.float32 and x.shape == (len(c), 27), "Bad feature matrix")
    require(c.shape == (len(x), 5) and c.dtype.kind in "iu", "Bad coordinate matrix")
    require(np.all(c[:, 2] <= c[:, 3]) and np.all(np.isfinite(x)), "Invalid input")
    require(np.all(c >= 0) and np.all(c[:, 4] < len(w.LABELS)), "Invalid coordinate")
    rows = list(map(tuple, c.tolist()))
    require(len(set(rows)) == len(rows), "Duplicate proposal")
    v = x.astype(np.float64)
    strength = np.column_stack((v[:, 1] / 5 + .55, v[:, -4], (v[:, -3:] + 1) / 2))
    require(np.all((strength >= -1e-7) & (strength <= 1 + 1e-7)), "Bad support scale")
    groups = defaultdict(list)
    for row, (doc, sent, start, end, tag) in enumerate(rows):
        groups[doc, sent, tag].append((start, end, row))
    extra = np.zeros((len(c), 2, 8), dtype=np.float64)
    for spans in groups.values():
        spans.sort()
        for n, (a, b, left) in enumerate(spans):
            for j in range(n + 1, len(spans)):
                lo, hi, right = spans[j]
                if lo > b:
                    break
                overlap = min(b, hi) - lo + 1
                union = max(b, hi) - a + 1
                # Sorting the intervals only speeds up the intersection search.
                for dst, src, width in ((left, right, b-a+1), (right, left, hi-lo+1)):
                    vec = extra[dst, int(src > dst)]
                    vec[0] += 1
                    vec[1] = max(vec[1], overlap / union)
                    vec[2:7] = np.maximum(vec[2:7], strength[src])
                    vec[7] = max(vec[7], overlap / width)
    extra[:, :, 0] = np.log1p(extra[:, :, 0])
    out = np.column_stack((x, extra.reshape(len(c), 16).astype(np.float32)))
    out[:, 10:20] = 0
    return out


def select(c, baseline, score):
    """The baseline determines the total for each document on this same input."""
    require(baseline.shape == score.shape == (len(c),), "Bad probability shape")
    for a in (baseline, score):
        require(np.all((a >= 0) & (a <= 1)), "Invalid probability")
    keep = np.zeros(len(c), dtype=bool)
    for d in np.unique(c[:, 0]):
        ix = np.flatnonzero(c[:, 0] == d)
        count = int(np.sum(baseline[ix] >= w.THRESHOLD))
        keep[ix[np.argsort(-score[ix], kind="stable")[:count]]] = True
    return keep


def matrix(x):
    require(x.shape[1:] == (43,) and np.all(np.isfinite(x)), "Invalid rank features")
    require(np.all(x[:, 0] == 1) and not x[:, 10:20].any(), "Wrong feature layout")
    return np.ascontiguousarray(x, dtype=np.float64)


def predict_score(x, model):
    v = matrix(x)
    coef = np.asarray(model["weights"], dtype=np.float64)
    require(model["n"] == 43 and coef.shape == (43,) and np.isfinite(coef).all(), "Bad fit")
    require(not coef[10:20].any(), "Unexpected class coefficients")
    spec = model["tree"]
    require(spec["config"] == w.tree.CONFIG and len(spec["trees"]) == 100, "Bad ensemble")
    out = np.full(len(v), spec["intercept"], dtype=np.float64)
    for table in spec["trees"]:
        indices = np.zeros(len(v), dtype=np.int64)
        nodes = np.asarray(table, dtype=np.float64)
        require(1 <= len(table) <= 15 and nodes.shape[1] == 4 and np.isfinite(nodes).all(),
                "Bad tree")
        for _ in range(w.tree.CONFIG["max_depth"]):
            col, threshold, a, b = nodes[indices].T
            active = np.flatnonzero(col >= 0)
            keys = col[active].astype(np.int64)
            require(np.all((keys < 43) & ((keys < 10) | (keys >= 20))), "Bad split")
            indices[active] = np.where(v[active, keys] <= threshold[active], a[active], b[active])
            require(np.all((indices >= 0) & (indices < len(table))), "Bad child")
        require(np.all(nodes[indices, 0] == -1), "Expected leaves")
        out += nodes[indices, 1]
    return w.tree.combine(w.expit(v @ coef), w.expit(out))


def fit(x, y):
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier
    require(sklearn.__version__ == "1.0.2", "Use the pinned training environment")
    v = matrix(x)
    require(y.shape == (len(v),) and set(np.unique(y)) == {0, 1}, "Bad targets")
    weight, _ = w.fit_cpu(v, y)
    tree = HistGradientBoostingClassifier(**w.tree.CONFIG).fit(v, y)
    require(tree.n_iter_ == 100 and not tree.do_early_stopping_, "Bad iteration count")
    model = dict(n=43, weights=weight.tolist(), tree=w.tree.export(tree))
    reference = w.tree.combine(w.expit(v @ weight), tree.predict_proba(v)[:, 1])
    require(np.allclose(reference, predict_score(v, model), atol=2.e-15, rtol=0), "Replay failed")
    return model


def identity():
    return {p.name: w.sha(p) for p in (Path(__file__), Path(guard.__file__))}


def train(train_file, gp_root, span_root, intro, scale8, reference, binding, out):
    np.random.seed(45)
    bound = w.load_json(binding)
    require(bound == guard.bind(reference, intro, scale8, "seven"), "Wrong binding")
    cfg = w.load_json(reference / "parameters.json")
    raw = w.lines(train_file)
    groups = w.groups_for(raw)
    require(groups == cfg["groups"] and w.sha(train_file) == cfg["train_sha256"],
            "Different training split")
    require([r["doc_id"] for r in raw] == cfg["training_ids"], "Training order")
    require(w.digest(raw) == cfg["train_docs_sha256"], "Training content")
    parts = []
    for i, ids in enumerate(groups):
        name = "fold" + str(i)
        tr = [q for q in raw if q["doc_id"] not in ids]
        held = [q for q in raw if q["doc_id"] in ids]
        docs = [dict(doc_id=q["doc_id"], sentences=q["sentences"]) for q in held]
        gp, span = gp_root / ("gp" + str(i)) / "short.npz", span_root / name / "short.npz"
        left, right = intro / name, scale8 / name
        w.alignment(docs, left, right, [q["doc_id"] for q in tr], cfg["train_sha256"])
        for root in (left, right):
            w.aligned(tr, held, i, gp, span, root)
        x, c, _ = w.features(docs, gp, span, left, right, out.parent)
        y, _ = w.targets(held, c)
        evidence = dict(x=w.hash_array(x), c=w.hash_array(c), y=w.hash_array(y),
                        gp=w.sha(gp), span=w.sha(span), intro=w.sha(left / "READY.sha256"),
                        scale8=w.sha(right / "READY.sha256"))
        require(evidence == cfg["sources"][i], "Changed training evidence")
        parts.append((expand(c, x), y))
        print("Verified", name, flush=True)
    z, y = (np.concatenate(v) for v in zip(*parts))
    model = fit(z, y)
    w.write_json(out, dict(model=model, code=identity(), bound=bound, matrix=w.hash_array(z)))


def predict(blind, gp, span, intro, scale8, reference, binding, params, out):
    base = reference / "parameters.json"
    cfg, bound, rank = map(w.load_json, (base, binding, params))
    require(rank["bound"] == bound and rank["code"] == identity(), "Changed reranker")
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
    scores = predict_score(expand(c, x), rank["model"])
    mask = select(c, baseline, scores)
    buf = w.Buffer()
    w.dump_predictions(buf, docs, c, mask)
    with out.open("xb") as f:
        f.write(buf.getvalue())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for fn, flags in ((train, ("train-file", "gp-root", "span-root")),
                      (predict, ("blind", "gp", "span", "params"))):
        cmd = sub.add_parser(fn.__name__)
        for key in flags + ("intro", "scale8", "reference", "binding", "out"):
            cmd.add_argument("--" + key, type=Path, required=True)
        cmd.set_defaults(fn=fn)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)
