"""Run from IE4ML with python -m evaluation."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

from . import __version__
from .data import convert, load, training_surfaces
from .report import evaluate, resample


def run(args):
    if args.command == "convert":
        papers, _ = load(args.input, args.source, sentence_local=args.sentence_local,
                         exclusive_end=args.exclusive_end)
        convert(papers, args.out)
        print(f"wrote {len(papers)} documents, "
              f"{sum(p.duplicates for p in papers.values())} duplicate mentions removed")
        return
    if args.bootstrap < 0:
        raise ValueError("--bootstrap must be nonnegative")
    files = [file.resolve() for file in (args.out, args.errors) if file]
    if len(set(files)) != len(files) or any(file.exists() for file in files):
        raise ValueError("select distinct new output paths (existing files are protected)")
    hashes = {}
    gold, hashes["gold"] = load(args.gold, "ner")
    pred, hashes["pred"] = load(args.pred, "predicted_ner")
    seen = None
    if args.train:
        train, hashes["train"] = load(args.train, "ner")
        if train.keys() & gold.keys():
            raise ValueError("--train overlaps --gold by doc_id, cannot compute unseen slice")
        seen = training_surfaces(train)
        del train
    base = None
    if args.compare:
        other, hashes["compare"] = load(args.compare, "predicted_ner")
        base = evaluate(gold, other, seen, strict=args.strict)
    with (args.errors.open("x", encoding="utf-8", newline="\n")
          if args.errors else nullcontext()) as events:
        report = evaluate(gold, pred, seen, strict=args.strict, events=events)
    report.update(version=__version__, sha256=hashes,
                  scoring="offline_proxy_exact_first_sorted_one_to_one",
                  bootstrap=resample(report, base, args.bootstrap, args.seed))
    if base is not None:
        report["baseline"] = base
    for role, result in (("candidate", report), ("baseline", base)):
        if result is not None:
            for field, value in result["input"].items():
                if field != "documents" and value:
                    print(f"warning: {role} {field}: {value}", file=sys.stderr)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(report, out, indent=2, ensure_ascii=False)
            out.write("\n")
        print(json.dumps({mode: report[mode]["micro"] for mode in ("partial", "exact")}))
    else:
        print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description="IE4ML task 1 offline proxy")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score", help="compute partial and exact NER diagnostics")
    score.add_argument("--gold", required=True, type=Path)
    score.add_argument("--pred", required=True, type=Path)
    score.add_argument("--train", type=Path, help="disjoint training corpus for unseen mentions")
    score.add_argument("--compare", type=Path, help="second predictions JSONL for paired comparison")
    score.add_argument("--out", type=Path, help="new JSON report file, default stdout")
    score.add_argument("--errors", type=Path, help="new JSONL file of FP/FN (candidate only)")
    score.add_argument("--bootstrap", type=int, default=2000, help="draws, 0 disables intervals")
    score.add_argument("--seed", type=int, default=42)
    score.add_argument("--strict", action="store_true", help="reject missing IDs and unknown labels")
    conv = sub.add_parser("convert", help="convert explicit source to predictions format")
    conv.add_argument("--input", required=True, type=Path)
    conv.add_argument("--source", required=True, choices=["ner", "empty", "predicted_ner"],
                      help="ner is only for local gold self-checks")
    conv.add_argument("--sentence-local", action="store_true")
    conv.add_argument("--exclusive-end", action="store_true")
    conv.add_argument("--out", type=Path, required=True)
    try:
        run(parser.parse_args())
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
