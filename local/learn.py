"""Cross-fit residual calibration on the four random training partitions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import edge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deberta"))
from evaluation.matching import pair


def cells(values):
    result = set()
    for row in values:
        if len(row) != 4 or any(type(x) is not int for x in row):
            raise ValueError("Expected integer sentence, start, end, type")
        s, l, r, k = row
        if min(s, l, k) < 0 or l > r or k >= 10 or tuple(row) in result:
            raise ValueError("Invalid or duplicate coordinate")
        result.add(tuple(row))
    return result


def example(points, score, keep, evidence):
    """Use inclusive document-level coordinates without the paper column."""
    pool = cells(points)
    if len(keep) != len(pool) or any(type(x) is not bool for x in keep):
        raise ValueError("Bad initial mask")
    a = {key: cells(evidence[key]) for key in edge.KEYS}
    a["pool"] = pool
    a["init"] = {tuple(p) for p, yes in zip(points, keep) if yes}
    a["shared"] = a["first"] & a["end"]
    occupied = defaultdict(set)
    for s, l, r, k in a["init"]:
        occupied[s, k].update(range(l, r + 1))
    extra = {q for q in a["shared"] if occupied[q[0], q[3]].isdisjoint(range(q[1], q[2] + 1))}
    a["final"] = a["init"] | extra
    return edge.build(points, score, keep, a)


def target(record, gold):
    g = cells(gold)
    refs = defaultdict(list)
    for s, l, r, k in sorted(g):
        refs[s].append((l, r, k))
    ps = record["sentences"]

    def hits(s, preds):
        return len(pair(refs[s], sorted(q[1:] for q in preds))[1])

    before = {s: hits(s, ps[s]) for s in set(ps) | set(refs)}
    y = []
    for q, sign in record["rows"]:
        s = q[0]
        after = hits(s, set(ps[s]) ^ {q})
        y.append(sign * (after - before[s]))
    edge.require(set(y) <= {0, 1}, "Unexpected change in hit count")
    return dict(record, y=np.asarray(y, int), gold=len(g), hit=sum(before.values()))


def fit(paths):
    if len(paths) != 4 or len(set(paths)) != 4:
        raise ValueError("Provide four different training folds")
    papers = {}
    for fold, path in enumerate(paths):
        rows = list(map(json.loads, path.read_bytes().splitlines()))
        edge.require(len(rows) == 20, "Expected 20 held-out training papers")
        for row in rows:
            i = row["index"]
            edge.require(type(i) is int and 0 <= i < 80 and i not in papers, "Repeated paper")
            rec = example(row["points"], row["score"], row["keep"], row["evidence"])
            papers[i] = fold, target(rec, row["gold"])
    return [edge.fit([rec for i, (f, rec) in sorted(papers.items()) if f != j]) for j in range(4)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs=4, type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    models = fit(args.folds)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(models, handle, sort_keys=True, allow_nan=False)
