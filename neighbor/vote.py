"""Fit and predict using the ordered overlap reranker and a learned third vote."""
import argparse
import sys
from pathlib import Path
import tempfile
import numpy as np
import network as net

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rerank"))
import rank
from rank import w, guard, require


def identity():
    paths = (Path(__file__), Path(net.__file__), Path(rank.__file__), Path(guard.__file__))
    return {p.name: w.sha(p) for p in paths}


def learn(matrix, targets, coords):
    """Fit after pooling held-out proposals in split order, without validation cuts."""
    center, scale = net.normal(matrix)
    scaled = net.transform(matrix, center, scale)
    state = {"center": center, "scale": scale}
    group = net.Graph(coords, coords[:, 0])
    for seed in net.SEEDS:
        fitted = net.train(group, scaled, targets, seed)
        state.update({str(seed) + "." + k: v for k, v in fitted.items()})
    return state


def extra(matrix, c, state):
    require(set(("center", "scale")).issubset(state), "Missing normalizer")
    for key in ("center", "scale"):
        z = state[key]
        require(z.shape == (43,) and np.isfinite(z).all(), "Invalid normalizer")
    scaled = net.transform(matrix, state["center"], state["scale"])
    group = net.Graph(c, c[:, 0])
    results = []
    for seed in net.SEEDS:
        prefix = str(seed) + "."
        model = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        require(all(np.isfinite(a).all() for a in model.values()), "Nonfinite parameters")
        results.append(net.predict(model, group, scaled))
    return np.mean(results, axis=0)


def combine(matrix, c, ordered, state):
    base = rank.predict_score(matrix, ordered)
    return (2.0 * base + extra(matrix, c, state)) / 3.0


def train(train_file, gp_root, span_root, intro, scale8, reference, binding, out):
    out.mkdir(exist_ok=False)
    np.random.seed(45)
    bound = w.load_json(binding)
    require(bound == guard.bind(reference, intro, scale8, "seven"), "Wrong binding")
    cfg = w.load_json(reference / "parameters.json")
    raw = w.lines(train_file)
    groups = w.groups_for(raw)
    require(
        groups == cfg["groups"] and w.sha(train_file) == cfg["train_sha256"],
        "Different training split",
    )
    require([r["doc_id"] for r in raw] == cfg["training_ids"], "Training order")
    require(w.digest(raw) == cfg["train_docs_sha256"], "Training content")
    parts = []
    offset = 0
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
        evidence = dict(
            x=w.hash_array(x),
            c=w.hash_array(c),
            y=w.hash_array(y),
            gp=w.sha(gp),
            span=w.sha(span),
            intro=w.sha(left / "READY.sha256"),
            scale8=w.sha(right / "READY.sha256"),
        )
        require(evidence == cfg["sources"][i], "Changed training evidence")
        global_c = c.copy()
        require(int(c[:, 0].max()) < len(held), "Unexpected document index")
        global_c[:, 0] += offset
        offset += len(held)
        parts.append((rank.expand(c, x), y, global_c))
        print("Verified", name, flush=True)
    require(offset == len(raw), "Incomplete folds")
    z, y, c = (np.concatenate(v) for v in zip(*parts))
    ordered = rank.fit(z, y)
    params = learn(z, y, c)
    state = out / "state.npz"
    with state.open("xb") as f:
        np.savez_compressed(f, **params)
    w.write_json(
        out / "model.json",
        dict(
            model=ordered, code=identity(), bound=bound, matrix=w.hash_array(z), state=w.sha(state)
        ),
    )


def predict(blind, gp, span, intro, scale8, reference, binding, params, out):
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
    mask = rank.select(c, baseline, score)
    buf = w.Buffer()
    w.dump_predictions(buf, docs, c, mask)
    with out.open("xb") as f:
        f.write(buf.getvalue())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for fn, flags in (
        (train, ("train-file", "gp-root", "span-root")),
        (predict, ("blind", "gp", "span", "params")),
    ):
        cmd = sub.add_parser(fn.__name__)
        for key in flags + ("intro", "scale8", "reference", "binding", "out"):
            cmd.add_argument("--" + key, type=Path, required=True)
        cmd.set_defaults(fn=fn)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)
