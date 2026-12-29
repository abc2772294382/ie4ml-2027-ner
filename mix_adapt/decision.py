"""Recompute the training-only gate against the original mixed and single-semantic fits."""
from guard import w, require
from pathlib import Path
import argparse
import audit
import decide


def run(train, semantic, original, adapted):
    rows = w.lines(train)
    groups = w.groups_for(rows)
    tr, _ = audit.load(train, "ner")
    configs = [w.load_json(folder / "parameters.json") for folder in (semantic, original, adapted)]
    require(all(c["train_sha256"] == w.sha(train) for c in configs), "Different training inputs")
    require(all(groups[i] == s["held"] for i, s in enumerate(configs[0]["sources"])), "Semantic split")
    require(all(c["groups"] == groups and c["implementation"] == w.implementation()
                for c in configs[1:]), "Mixed fit mismatch")
    for b, d in zip(configs[1]["sources"], configs[2]["sources"]):
        require(all(b[k] == d[k] for k in ("gp", "span", "intro")), "Changed common source")
        require(b["scale8"] != d["scale8"], "Same right export in both fits")
    refs = {"soft": decide.measure(tr, groups, semantic, "soft"),
            "mix": audit.mixed(tr, groups, original)}
    new = audit.mixed(tr, groups, adapted)
    comparisons = {k: decide.compare(new, ref) for k, ref in refs.items()}
    checks = {k: decide.gate(d) for k, d in comparisons.items()}
    for k, limit in (("soft", .003), ("mix", .0015)):
        checks[k]["effect"] = comparisons[k]["delta"] >= limit
    return dict(parameters=w.sha(adapted / "parameters.json"), checks=checks, comparisons=comparisons,
                passed=all(all(row.values()) for row in checks.values()),
                metrics={k: new["result"][k]["micro"] for k in ("partial", "exact")})


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "semantic", "original", "adapted", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = vars(parser.parse_args())
    dest = args.pop("out")
    w.write_json(dest, run(**args))
