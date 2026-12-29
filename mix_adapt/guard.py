"""Bind the existing mix fit to its word-level sources and enforce the intended 8B variant."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CROSS_SYSTEMS", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT / "mix"))
import workflow as w

SEVEN = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def variant(cfg, mode):
    require(mode in ("seven", "qv"), "Unknown projection family")
    require(not cfg.get("context_variant"), "The right encoder must have no prefix")
    if mode == "seven":
        require(cfg.get("architecture") == "seven_projections" and cfg.get("targets") == SEVEN
                and cfg.get("extra_seed") == 450708, "Wrong projection metadata")
        require(cfg["selection"] == "fixed_epoch_3", "Expected a fixed third epoch")
    else:
        require("architecture" not in cfg and "extra_seed" not in cfg
                and cfg.get("targets", SEVEN[:2]) == SEVEN[:2], "Expected the original Q/V export")


def family(left, right, mode):
    variant(right, mode)
    require(left.get("context_variant") == "intro96_same_document", "Wrong prefix policy")
    require(left.get("targets", SEVEN[:2]) == SEVEN[:2] and "extra_seed" not in left,
            "Unexpected left projection family")
    return [[cfg["model"], cfg["revision"], cfg.get("assets", cfg.get("assets_sha256")),
             cfg["seed"], cfg["epochs"], cfg["rank"], cfg["alpha"], cfg["lanes"],
             cfg["gamma"], cfg["background"], cfg["lr"], cfg["budget"], cfg["warmup"],
             cfg["clip"], cfg["weight_decay"]] for cfg in (left, right)]


def bind(fit, intro, scale8, mode):
    params = fit / "parameters.json"
    p = w.load_json(params)
    require(p["implementation"] == w.implementation() and p["threshold"] == w.THRESHOLD,
            "Unexpected mix implementation")
    require(len(p["groups"]) == len(p["sources"]) == 4, "Expected four folds")
    signature = None
    for i, record in enumerate(p["sources"]):
        folders = (intro / f"fold{i}", scale8 / f"fold{i}")
        left, right = [w.receipt(folder) for folder in folders]
        for cfg, root, name in zip((left, right), folders, ("intro", "scale8")):
            require(w.sha(root / "READY.sha256") == record[name], "Wrong fit evidence")
            require(cfg["fold"] == i and cfg["scoring_ids"] == p["groups"][i], "Fold mismatch")
            require(cfg["training_ids"] == [k for k in p["training_ids"] if k not in p["groups"][i]],
                    "Unexpected training complement")
            require(cfg["train_sha256"] == p["train_sha256"], "Training input mismatch")
        sig = family(left, right, mode)
        require(all(row[2] for row in sig), "Missing base asset identity")
        require(signature in (None, sig), "Mixed source families")
        signature = sig
    return dict(parameters=w.sha(params), variant=mode, family=signature)


def check(binding, params, intro, scale8, mode):
    require(binding["variant"] == mode and binding["parameters"] == w.sha(params), "Wrong bound fit")
    left, right = w.receipt(intro), w.receipt(scale8)
    require(family(left, right, mode) == binding["family"], "Changed encoder family")
    if left.get("input_sha256") or right.get("input_sha256"):
        require(left.get("input_sha256") == right.get("input_sha256") and
                left.get("raw_sha256") == right.get("raw_sha256"), "Different blind sources")


def main():
    if not __debug__:
        raise SystemExit("Enable assertions for the upstream workflow")
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="task", required=True)
    for task in ("bind", "predict"):
        parser = sub.add_parser(task)
        parser.add_argument("--mode", choices=["seven", "qv"], required=True)
        names = ["fit", "intro", "scale8", "out"]
        if task == "predict":
            names += ["binding", "blind", "gp", "span"]
        for name in names:
            parser.add_argument("--" + name, type=Path, required=True)
    a = cli.parse_args()
    if a.task == "bind":
        w.write_json(a.out, bind(a.fit, a.intro, a.scale8, a.mode))
    else:
        params = a.fit / "parameters.json"
        check(w.load_json(a.binding), params, a.intro, a.scale8, a.mode)
        w.predict(a.out, blind=a.blind, gp=a.gp, span=a.span,
                  intro=a.intro, scale8=a.scale8, params=params)


if __name__ == "__main__":
    main()
