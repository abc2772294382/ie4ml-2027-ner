"""Fit four paper-level calibrations from out-of-fold training scores."""
import argparse
import json
from pathlib import Path
import random
import sys
import numpy as np

from pressure import observation, pressure, fit

def check(ok, message):
    if not ok:
        raise ValueError(message)

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "local"), str(ROOT / "pointer")]
from learn import cells, example, target
from loader import TAGS


def assemble(train_file, partitions):
    docs = list(map(json.loads, train_file.read_bytes().splitlines()))
    ids = [d["doc_id"] for d in docs]
    check(len(set(ids)) == len(ids) == 80 and len(partitions) == 4, "Training coverage")
    order = sorted(ids)
    random.Random(45).shuffle(order)
    records = {}
    for j, path in enumerate(partitions):
        indices = {i for i, key in enumerate(ids) if key in order[j::4]}
        for row in map(json.loads, path.read_bytes().splitlines()):
            i = row["index"]
            check(type(i) is int and i in indices and i not in records, "Training fold")
            indices.remove(i)
            doc = docs[i]
            check(len(doc["ner"]) == len(doc["sentences"]), "Training annotations")
            limits = np.cumsum([0] + list(map(len, doc["sentences"])))
            gold = {(s, l, r, TAGS.index(t)) for s, group in enumerate(doc["ner"]) for l, r, t in group}
            check(cells(row["gold"]) == gold, "Gold mismatch")
            ev = row["evidence"]
            for group in (row["points"], row["gold"], *ev.values()):
                for s, l, r, k in cells(group):
                    check(s + 1 < len(limits) and limits[s] <= l <= r < limits[s+1], "Word axis")
            rec = example(row["points"], row["score"], row["keep"], ev)
            reference = row["reference"]
            chosen = int(np.sum(row["keep"]))
            check(type(reference) is int and 0 <= reference <= len(row["points"]), "Original quota")
            check(abs(chosen - reference) <= (reference + 19) // 20, "Count bounds")
            records[i] = j, observation(target(rec, row["gold"]), pressure(chosen, reference))
        check(not indices, "Missing paper")
    return [fit([r for _, (k, r) in sorted(records.items()) if k != j]) for j in range(4)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--folds", type=Path, nargs=4, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    models = assemble(a.train, a.folds)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(models, f, sort_keys=True, allow_nan=False)
