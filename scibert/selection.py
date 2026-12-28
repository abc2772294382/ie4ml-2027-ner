"""Local partial micro F1 estimate used for model selection."""
from recipe import CUTOFF, EPOCH, GRID, require, sha
from submission.preflight import read_local, validate


def overlaps(x, y):
    return x[0] <= y[1] and y[0] <= x[1]


def pair(gold, predicted):
    common = set(gold).intersection(predicted)
    exact = {g: g for g in gold if g in common}
    edges = {g: [p for p in predicted if g[2] == p[2] and overlaps(g, p)] for g in gold}
    partial = exact.copy()
    used = set(common)
    for g, options in edges.items():
        if g not in common:
            for p in options:
                if p not in used:
                    partial[g] = p
                    used.add(p)
                    break
    return partial


def metrics(tp, predicted, gold):
    return {
        "tp": tp, "fp": predicted - tp, "fn": gold - tp,
        "predicted": predicted, "gold": gold,
        "precision": tp / predicted if predicted else 0.0,
        "recall": tp / gold if gold else 0.0,
        "f1": 2 * tp / (predicted + gold) if predicted + gold else 0.0,
    }


def totals(rows):
    tp = predicted = gold = 0
    for row in rows:
        tp += row["tp"]
        predicted += row["predicted"]
        gold += row["gold"]
    return metrics(tp, predicted, gold)


def scores(gold, path):
    predictions = validate({d["doc_id"]: d["sentences"] for d in gold}, read_local(path))
    results = {}
    for d in gold:
        tp = predicted = count = 0
        guess = predictions[d["doc_id"]]
        require(len(d["ner"]) == len(guess), "wrong number of sentences")
        for truth, entities in zip(d["ner"], guess):
            unique = sorted(set(map(tuple, truth)))
            tp += len(pair(unique, entities))
            count += len(unique)
            predicted += len(entities)
        results[d["doc_id"]] = metrics(tp, predicted, count)
    return results


def select(gold, run):
    curve = {e: totals(scores(gold, run / f"epoch{e}.jsonl").values())["f1"]
             for e in range(1, 4)}
    epoch = max(curve, key=curve.get)
    return {"curve": curve, "epoch": epoch, "matches_recipe": epoch == EPOCH}


def choose(rows, longest):
    keys = list(rows[0.50])

    def best(subset):
        return max(rows, key=lambda t: (totals(rows[t][k] for k in subset)["f1"],
                                        -abs(t - 0.50), -t))

    folds = {k: best([i for i in keys if i != k]) for k in keys}
    held = {k: rows[t][k] for k, t in folds.items()}
    base = rows[0.50]
    wins = sum(held[k]["f1"] > base[k]["f1"] for k in keys)
    delta = totals(held.values())["f1"] - totals(base.values())["f1"]

    def without(data):
        return totals(v for k, v in data.items() if k != longest)["f1"]

    no_long = without(held) - without(base)
    full = best(keys)
    chosen = full if delta >= 0.005 and wins >= 7 and no_long >= 0.002 else 0.50
    return dict(grid={t: totals(data.values())["f1"] for t, data in rows.items()},
                fold_counts={t: list(folds.values()).count(t) for t in rows},
                wins=wins, held_f1=totals(held.values())["f1"], delta=delta,
                delta_without_longest=no_long, best_full=full, chosen=chosen,
                matches_recipe=(chosen == CUTOFF))


def calibrate(gold, run, grid):
    require(sha(run / f"epoch{EPOCH}.jsonl") == sha(grid / "t50.jsonl"),
            "checkpoint replay differs at 0.50")
    longest = max(gold, key=lambda d: sum(map(len, d["sentences"])))["doc_id"]
    return choose({t: scores(gold, grid / f"t{round(t*100)}.jsonl") for t in GRID}, longest)
