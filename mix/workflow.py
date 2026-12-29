"""One fixed four-encoder experiment. Execute train and predict as separate processes."""
import argparse
import os
import sys
import tempfile
from pathlib import Path
import tree
import average
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("CROSS_SYSTEMS", HERE.parent)).resolve()
sys.path.insert(0, str(ROOT / "semq"))
from pipeline import groups_for, targets, aligned, write_json, hash_array, code
from signals import sha, load_json, lines, LABELS, THRESHOLD, GP_FLOOR, PENALTY, compact, dump_predictions
from semantic import build, digest, FIELDS, SCALE
from apply import complete, Buffer
from logistic import expit, fit_cpu
sys.path.append(str(ROOT / "qwen"))
from token_ner.tags import segments, LABELS as parser_labels

assert __debug__ and tuple(parser_labels) == LABELS and len(FIELDS) == tree.WIDTH == 27
assert THRESHOLD == tree.THRESHOLD == .38 and PENALTY == 10 and SCALE == 6 and GP_FLOOR == -4
MODELS = (("Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539"),
          ("Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"))
FILES = {"predictions.npz", "predictions.jsonl", "index.npz", "config.json",
         "gap.npz", "roles.npz", "short.npz", "fixed05.npz"}


def implementation():
    files = {p: sha(HERE / p) for p in ("workflow.py", "average.py", "tree.py")}
    for p in ("qwen/token_ner/tags.py", "deberta/evaluation/matching.py", "cross/apply.py", "semq/bridge.py"):
        files[p] = sha(ROOT / p)
    files.update(code())
    return files


def receipt(folder):
    rows = [s.split() for s in (folder / "READY.sha256").read_text().splitlines()]
    assert len(rows) == len(FILES) and {k for _, k in rows} == FILES
    assert all(sha(folder / k) == h for h, k in rows)
    cfg = load_json(folder / "config.json")
    assert cfg["full_sha256"] == sha(folder / "predictions.npz")
    assert cfg["prediction_sha256"] == sha(folder / "predictions.jsonl")
    return cfg


def alignment(docs, left, right, training_ids, tr_sha):
    if any(set(d) != {"doc_id", "sentences"} for d in docs):
        raise ValueError("Expected a two-field projection")
    ids = [d["doc_id"] for d in docs]
    assert len(set(ids)) == len(ids) and not set(ids).intersection(training_ids)
    configs = [receipt(p) for p in (left, right)]
    for i, cfg in enumerate(configs):
        assert (cfg["model"], cfg["revision"]) == MODELS[i]
        if i == 0:
            assert cfg["context_variant"] == "intro96_same_document"
        else:
            assert not cfg.get("context_variant")
        assert cfg["seed"] == 45 and cfg["epochs"] == 3 and cfg["threshold"] == 0
        assert cfg["selection"] in ("fixed_epoch_3", "best_raw_epoch_3")
        assert cfg["rank"] == 8 and cfg["alpha"] == 16 and cfg["lanes"] == 2
        assert tuple(cfg["labels"]) == LABELS and cfg["tags"] == list("OBILU")
        assert cfg["train_sha256"] == tr_sha and cfg["training_ids"] == training_ids
        assert cfg["scoring_ids"] == ids and cfg["scoring_tokens_sha256"] == digest(docs)
        assert cfg["by_doc_tokens_sha256"] == {d["doc_id"]: digest(d["sentences"]) for d in docs}
        assert set(cfg["training_by_doc"]) == set(training_ids)
        assert not set(cfg["training_by_doc"].values()).intersection(cfg["by_doc_tokens_sha256"].values())
    a, b = configs
    for key in ("training_by_doc", "training_tokens_sha256", "train_docs_sha256", "fold",
                "gamma", "background", "lr", "budget", "clip", "warmup", "weight_decay"):
        assert a[key] == b[key]
    return a, b


def features(docs, gp, span, left, right, scratch):
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        scores = Path(tmp) / "scores"
        average.generate(docs, left, right, scores, LABELS, segments)
        return build(docs, gp, span, scores)


def train_pair(x, y):
    vals = tree.matrix(x)
    w, _ = fit_cpu(vals, y)
    model = tree.train(vals, y)
    assert type(model._loss).__name__ == "BinaryCrossEntropy"
    t = tree.export(model)
    tree.checked(vals, t, model.predict_proba(vals)[:, 1])
    return dict(n=27, weights=w.tolist(), tree=t)


def probabilities(x, model):
    v = tree.matrix(x)
    w = np.asarray(model["weights"], np.float64)
    assert model["n"] == 27 and w.shape == (27,) and np.isfinite(w).all()
    linear = expit(v @ w)
    nonlinear = tree.replay(model["tree"], v)
    return np.column_stack((linear, nonlinear, tree.combine(linear, nonlinear)))


def train(train_file, gp_root, span_root, intro, scale8, out):
    import sklearn
    assert sklearn.__version__ == "1.0.2"
    raw = lines(train_file)
    groups = groups_for(raw)
    tr_sha = sha(train_file)
    out.mkdir(parents=True, exist_ok=False)
    np.random.seed(45)
    parts, inputs = [], []
    for i, ids in enumerate(groups):
        name = f"fold{i}"
        tr = [d for d in raw if d["doc_id"] not in ids]
        held = [d for d in raw if d["doc_id"] in ids]
        docs = [dict(doc_id=d["doc_id"], sentences=d["sentences"]) for d in held]
        gp = gp_root / f"gp{i}" / "short.npz"
        span = span_root / name / "short.npz"
        left, right = intro / name, scale8 / name
        a, b = alignment(docs, left, right, [d["doc_id"] for d in tr], tr_sha)
        assert a["fold"] == b["fold"] == i
        for root in (left, right):
            aligned(tr, held, i, gp, span, root)
        x, c, _ = features(docs, gp, span, left, right, out)
        y, _ = targets(held, c)
        parts.append((x, c, y))
        inputs.append(dict(x=hash_array(x), c=hash_array(c), y=hash_array(y),
                           gp=sha(gp), span=sha(span), intro=sha(left/"READY.sha256"),
                           scale8=sha(right/"READY.sha256")))
        print("Prepared", name, flush=True)
    for i in range(5):
        use = tree.assign(groups, i)
        xfit = np.concatenate([parts[j][0] for j in use])
        yfit = np.concatenate([parts[j][2] for j in use])
        model = train_pair(xfit, yfit)
        if i < 4:
            x, c, _ = parts[i]
            p = probabilities(x, model)
            with (out/f"fold{i}.npz").open("xb") as f:
                np.savez_compressed(f, coords=c, doc_ids=groups[i], probabilities=p)
            write_json(out / f"fold{i}.json", model)
        else:
            write_json(out/"parameters.json", dict(model=model, threshold=THRESHOLD, fields=FIELDS,
                       sources=inputs, groups=groups, training_ids=[d["doc_id"] for d in raw],
                       train_sha256=tr_sha, train_docs_sha256=digest(raw), implementation=implementation()))
        print("Fitted", i, flush=True)


def compute(blind, gp, span, intro, scale8, params, scratch):
    cfg = load_json(params)
    assert cfg["implementation"] == implementation()
    assert tuple(cfg["fields"]) == FIELDS and cfg["threshold"] == THRESHOLD
    assert len(cfg["training_ids"]) == len(set(cfg["training_ids"])) == 80
    docs = lines(blind)
    a, b = alignment(docs, intro, scale8, cfg["training_ids"], cfg["train_sha256"])
    assert a["fold"] == b["fold"] and a["fold"] in ("validation", "evaluation")
    assert a["train_docs_sha256"] == cfg["train_docs_sha256"]
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        tables = []
        for name, path in (("gp", gp), ("span", span)):
            complete(docs, path, name == "gp")
            table = Path(tmp)/(name+".npz")
            compact(path, docs, table, name)
            tables.append(table)
        x, c, _ = features(docs, *tables, intro, scale8, tmp)
    p = probabilities(x, cfg["model"])
    buf = Buffer()
    dump_predictions(buf, docs, c, p[:, 2] >= THRESHOLD)
    return buf.getvalue(), c, p, hash_array(x)


def predict(out, **args):
    raw, _, _, _ = compute(scratch=out.parent, **args)
    with out.open("xb") as f:
        f.write(raw)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for fn, keys in ((train, ("train-file", "gp-root", "span-root")),
                     (predict, ("blind", "gp", "span", "params"))):
        cmd = sub.add_parser(fn.__name__)
        for k in keys + ("intro", "scale8", "out"):
            cmd.add_argument("--"+k, type=Path, required=True)
        cmd.set_defaults(fn=fn)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)

