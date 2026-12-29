"""Audit the single, predeclared mix against the preceding semantic baseline using training folds only."""
from collections import Counter
from pathlib import Path
import argparse
import workflow as w
from evaluation.data import load, Paper, training_surfaces, surface
from evaluation.matching import pair
from evaluation.report import evaluate, totals
import decide
import numpy as np


def mixed(tr, groups, folder):
    pred, unseen = {}, Counter()
    for i, ids in enumerate(groups):
        with np.load(folder/f"fold{i}.npz", allow_pickle=False) as f:
            assert list(f["doc_ids"]) == ids
            c, q = f["coords"], f["probabilities"]
        assert len(c) == len(set(map(tuple, c))) and q.shape == (len(c), 3)
        assert np.array_equal(q[:, 2], w.tree.combine(q[:, 0], q[:, 1]))
        assert ((0 <= q) & (q <= 1)).all()
        seen = training_surfaces({k: v for k, v in tr.items() if k not in ids})
        for k in ids:
            pred[k] = Paper(tr[k].sentences, [[] for _ in tr[k].sentences], 0)
        for d, s, a, b, t in c[q[:, 2] >= w.THRESHOLD].tolist():
            pred[ids[d]].entities[s].append((a, b, w.LABELS[t]))
        for key in ids:
            start = 0
            for words, gold, guess in zip(tr[key].sentences, tr[key].entities, pred[key].entities):
                guess.sort()
                assert all(start <= a <= b < start+len(words) for a, b, t in guess)
                matched = pair(gold, guess)[1]
                for role, rows, hits in (("p", guess, set(matched.values())), ("g", gold, matched)):
                    for e in rows:
                        if surface(words, start, e) not in seen:
                            unseen[role] += 1
                            unseen[role+"hit"] += e in hits
                start += len(words)
    result = evaluate(tr, pred, strict=True)
    per = result["partial"]["by_document"]
    return dict(result=result, short=totals(v for v in per.values() if v["tokens"] < 6000)["f1"],
                groups=[totals(per[k] for k in ids)["f1"] for ids in groups],
                unseen_P=unseen["phit"]/max(1, unseen["p"]), unseen_R=unseen["ghit"]/max(1, unseen["g"]))


def audit(train, semantic, fit, out):
    cfg = w.load_json(fit/"parameters.json")
    old = w.load_json(semantic/"parameters.json")
    groups = w.groups_for(w.lines(train))
    assert old["train_sha256"] == cfg["train_sha256"] == w.sha(train)
    assert cfg["implementation"] == w.implementation() and groups == cfg["groups"]
    assert all(ids == old["sources"][i]["held"] for i, ids in enumerate(groups))
    tr, _ = load(train, "ner")
    ref = decide.measure(tr, groups, semantic, "soft")
    new = mixed(tr, groups, fit)
    changes = decide.compare(new, ref)
    tests = decide.gate(changes)
    tests["effect"] = changes["delta"] >= .003
    metrics = {k: {m: r["result"][m]["micro"] for m in ("partial", "exact")}
               for k, r in (("soft", ref), ("mix", new))}
    w.write_json(out, dict(parameters=w.sha(fit/"parameters.json"), changes=changes,
                           tests=tests, passed=all(tests.values()), metrics=metrics))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "semantic", "fit", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    audit(**vars(cli.parse_args()))

