"""Micro counts, per-paper diagnostics, and paired document bootstrap."""
from collections import Counter, defaultdict
import json
import random

from .data import LABELS, align, surface
from .matching import pair, reason, tags

MODES = ("partial", "exact")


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


def summarize_slices(counts, side):
    result = {}
    for key, (hits, count) in sorted(counts.items()):
        if side == "gold":
            result[key] = {"tp": hits, "gold": count, "fn": count - hits,
                           "recall": hits / count if count else 0.0}
        else:
            result[key] = {"tp": hits, "predicted": count, "fp": count - hits,
                           "precision": hits / count if count else 0.0}
    return result


class Breakdown:
    def __init__(self, seen):
        self.types = defaultdict(Counter)
        self.papers = {}
        self.reasons = {"fp": Counter(), "fn": Counter()}
        self.slices = {}
        keys = ["nested", "inner", "outer", "same_span_multi_type", "overlap", "isolated"]
        if seen is not None:
            keys += ["seen", "unseen"]
        for side in ("gold", "predicted"):
            self.slices[side] = {key: [0, 0] for key in keys}

    def sentence(self, name, i, mode, gold, pred, matches, groups, events):
        used = set(matches.values())
        for side, entities, hits, opposite, error in (
            ("gold", gold, matches, pred, "fn"),
            ("predicted", pred, used, gold, "fp"),
        ):
            for ent in entities:
                hit = ent in hits
                self.types[ent[2]][side] += 1
                if side == "gold" and hit:
                    self.types[ent[2]]["tp"] += 1
                for key in groups[side][ent]:
                    counts = self.slices[side][key]
                    counts[0] += int(hit)
                    counts[1] += 1
                if not hit:
                    cause = reason(ent, opposite, mode)
                    self.reasons[error][cause] += 1
                    if events is not None:
                        events.write(json.dumps({
                            "doc_id": name, "sentence": i, "mode": mode, "error": error,
                            "entity": ent, "reason": cause, "slices": groups[side][ent],
                        }, ensure_ascii=False) + "\n")

    def finish(self):
        per_type = {}
        for label in sorted(set(LABELS) | self.types.keys()):
            counts = self.types[label]
            per_type[label] = metrics(counts["tp"], counts["predicted"], counts["gold"])
        micro = totals(self.papers.values())
        if micro != totals(per_type.values()):
            raise RuntimeError("inconsistent document and class counts")
        return {
            "micro": micro, "by_document": self.papers, "by_type": per_type,
            "gold_slices": summarize_slices(self.slices["gold"], "gold"),
            "prediction_slices": summarize_slices(self.slices["predicted"], "predicted"),
            "error_counts": self.reasons,
        }


def evaluate(gold, predicted, seen=None, *, strict=False, events=None):
    """Score data.load() outputs. Missing IDs contribute all their gold mentions."""
    meta = align(gold, predicted, strict)
    result = {mode: Breakdown(seen) for mode in MODES}
    sensitivity = Counter()
    by_document = {}
    for name in sorted(gold):
        paper = gold[name]
        guesses = predicted[name].entities if name in predicted else [[] for _ in paper.sentences]
        doc_diag = Counter()
        offset = n_gold = n_pred = 0
        hits = Counter()
        for i, (tokens, truth, guess) in enumerate(zip(paper.sentences, paper.entities, guesses)):
            exact, partial, diag = pair(truth, guess)
            doc_diag.update(diag)
            groups = {
                side: {s: tags(s, spans, surface(tokens, offset, s), seen) for s in spans}
                for side, spans in (("gold", truth), ("predicted", guess))
            }
            for mode, matches in (("partial", partial), ("exact", exact)):
                hits[mode] += len(matches)
                result[mode].sentence(name, i, mode, truth, guess, matches, groups, events)
            n_gold += len(truth)
            n_pred += len(guess)
            offset += len(tokens)
        for mode in MODES:
            result[mode].papers[name] = {
                **metrics(hits[mode], n_pred, n_gold),
                "sentences": len(paper.sentences), "tokens": sum(map(len, paper.sentences)),
                "raw_gold": n_gold + paper.duplicates,
            }
        sensitivity.update(doc_diag)
        by_document[name] = dict(doc_diag)
    scores = {mode: result[mode].finish() for mode in MODES}
    micro = scores["partial"]["micro"]
    max_score = metrics(sensitivity["max_one_to_one_tp"], micro["predicted"], micro["gold"])
    scores["sensitivity"] = {
        "counts": dict(sensitivity), "by_document": by_document,
        "max_one_to_one": max_score,
        "f1_gain_if_maximized": max_score["f1"] - micro["f1"],
    }
    scores["input"] = meta
    return scores


def percentile(values, fraction):
    pos = (len(values) - 1) * fraction
    low = int(pos)
    return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (pos - low)


def leave_out(system, key):
    """Remove one paper's counts, retaining the pooled micro denominator."""
    full, paper = system["micro"], system["by_document"][key]
    return metrics(*(full[k] - paper[k] for k in ("tp", "predicted", "gold")))["f1"]


def resample(candidate, baseline, samples, seed):
    """Draw the same N papers with replacement for both systems, then recompute micro."""
    rng = random.Random(seed)
    ids = sorted(candidate["partial"]["by_document"])
    output = {"samples": samples, "seed": seed, "unit": "document"}
    for mode in MODES:
        current = candidate[mode]
        base = baseline[mode] if baseline is not None else None
        output[mode] = {"f1": current["micro"]["f1"]}
        if base is not None:
            excluded = {k: leave_out(current, k) - leave_out(base, k)
                        for k in ids} if len(ids) > 1 else {}
            output[mode].update(
                baseline_f1=base["micro"]["f1"],
                delta_f1=current["micro"]["f1"] - base["micro"]["f1"],
                delta_by_document={k: current["by_document"][k]["f1"] -
                                   base["by_document"][k]["f1"] for k in ids},
                leave_one_out_delta_f1=excluded,
                leave_one_out_range=[min(excluded.values()), max(excluded.values())]
                if excluded else None,
            )
    dist = defaultdict(list)
    for _ in range(samples):
        draw = rng.choices(ids, k=len(ids))
        for mode in MODES:
            value = totals(candidate[mode]["by_document"][key] for key in draw)["f1"]
            dist[mode, "f1"].append(value)
            if baseline is not None:
                reference = totals(baseline[mode]["by_document"][key] for key in draw)["f1"]
                dist[mode, "delta_f1"].append(value - reference)
    for (mode, key), values in dist.items():
        values.sort()
        output[mode][key + "_ci95"] = [percentile(values, f) for f in (0.025, 0.975)]
    return output
