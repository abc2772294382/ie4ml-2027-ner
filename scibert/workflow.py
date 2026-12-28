"""Offline IE4ML Task 1 workflow. Only model commands need third-party packages."""
import argparse
import json
from pathlib import Path

from recipe import EPOCH, blind, check_base, labelled, prepare, project_evaluation, require
from submission.preflight import Invalid


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    fields = {
        "prepare": "train validation out",
        "train": "base train blind out",
        "select": "validation run",
        "grid": "base blind checkpoint out",
        "calibrate": "validation run grid",
        "project": "input out",
        "predict": "base blind checkpoint out",
    }
    for action, names in fields.items():
        p = commands.add_parser(action, allow_abbrev=False)
        for name in names.split():
            p.add_argument("--" + name, type=Path, required=True)
        if "base" in names.split():
            p.add_argument("--device", required=True, help="BF16-capable device, e.g. cuda:0")
        if "checkpoint" in names.split():
            p.add_argument("--reference", action="store_true",
                           help="Require the exact historical checkpoint bytes")
    return parser.parse_args()


def run(a):
    if a.action == "prepare":
        prepare(a.train, a.validation, a.out)
    elif a.action == "project":
        project_evaluation(a.input, a.out)
    elif a.action in ("select", "calibrate"):
        import selection
        gold = labelled(a.validation, "validation")
        choice = selection.select(gold, a.run)
        if a.action == "calibrate":
            require(choice["epoch"] == EPOCH, "epoch mismatch, stop reproduction")
            choice.update(selection.calibrate(gold, a.run, a.grid))
        print(json.dumps(choice, indent=2))
        require(choice["matches_recipe"], "selection differs from historical recipe")
    else:
        require(__debug__, "run without Python optimization")
        check_base(a.base)
        docs = blind(a.blind, "evaluation" if a.action == "predict" else "validation")
        import model
        if a.action == "train":
            model.train(a, labelled(a.train, "train"), docs)
        else:
            model.infer(a, docs)


if __name__ == "__main__":
    try:
        run(parse_args())
    except Invalid as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit("Stopped (" + type(exc).__name__ +
                         "). Check input files, environment, device and output paths.") from None
