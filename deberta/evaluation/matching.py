"""Typed inclusive intervals within a single sentence. Inputs are unique and sorted."""
from collections import Counter, deque


def overlaps(x, y):
    return x[0] <= y[1] and y[0] <= x[1]


def maximum_matching(edges, initial):
    """Augment a greedy matching by alternating paths (no recursion)."""
    gold_to_pred = initial.copy()
    pred_to_gold = {p: g for g, p in initial.items()}
    for root in edges:
        if root in gold_to_pred:
            continue
        queue = deque([root])
        parent = {}
        while queue:
            g = queue.popleft()
            free = None
            for p in edges[g]:
                if p in parent:
                    continue
                parent[p] = g
                if p not in pred_to_gold:
                    free = p
                    break
                queue.append(pred_to_gold[p])
            if free is not None:
                while free is not None:
                    g = parent[free]
                    prev = gold_to_pred.get(g)
                    gold_to_pred[g] = free
                    pred_to_gold[free] = g
                    free = prev
                break
    return gold_to_pred


def pair(gold, predicted):
    """Return exact, exact-first greedy partial, and diagnostics on alternative rules."""
    common = set(gold).intersection(predicted)
    exact = {g: g for g in gold if g in common}
    edges = {g: [p for p in predicted if g[2] == p[2] and overlaps(g, p)] for g in gold}
    degrees = Counter(p for options in edges.values() for p in options)
    partial = exact.copy()
    used = set(common)
    for g, options in edges.items():
        if g not in common:
            for p in options:
                if p not in used:
                    partial[g] = p
                    used.add(p)
                    break
    upper = len(maximum_matching(edges, partial))
    return exact, partial, {
        "gold_with_multiple_candidates": sum(len(ps) > 1 for ps in edges.values()),
        "pred_with_multiple_candidates": sum(n > 1 for n in degrees.values()),
        "gold_with_any_match": sum(bool(ps) for ps in edges.values()),
        "pred_with_any_match": len(degrees),
        "max_one_to_one_tp": upper,
        "extra_tp_if_maximized": upper - len(partial),
    }


def tags(span, spans, surface, seen):
    """Describe a mention on its own side of the match, ignoring other types' priority."""
    a, b, _ = span
    adjacent = [s for s in spans if s != span and overlaps(span, s)]
    result = {"overlap" if adjacent else "isolated"}
    if any(s[:2] == span[:2] for s in adjacent):
        result.add("same_span_multi_type")
    if any(s[0] <= a and b <= s[1] and s[:2] != span[:2] for s in adjacent):
        result.update(("inner", "nested"))
    if any(a <= s[0] and s[1] <= b and s[:2] != span[:2] for s in adjacent):
        result.update(("outer", "nested"))
    if seen is not None:
        result.add("seen" if surface in seen else "unseen")
    return sorted(result)


def reason(span, opposite, mode):
    adjacent = [s for s in opposite if overlaps(span, s)]
    if any(s[2] == span[2] for s in adjacent):
        return "boundary" if mode == "exact" else "competing_match"
    if any(s[:2] == span[:2] for s in adjacent):
        return "wrong_type_same_span"
    if adjacent:
        return "wrong_type_overlap"
    return "no_overlap"
