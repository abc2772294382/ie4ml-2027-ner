"""CLI with no submission, download, or public release operation."""
import argparse
import json
from pathlib import Path

from .preflight import Invalid, run


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("check", "pack", "verify"))
    parser.add_argument("--source", required=True, choices=("synthetic", "validation", "evaluation"))
    parser.add_argument("--input", type=Path, required=True, help="Pinned unlabeled JSONL")
    parser.add_argument("--pred", type=Path, required=True, help="Four-field prediction JSONL")
    parser.add_argument("--archive", type=Path, help="Required for verify or reviewed evaluation pack")
    args = parser.parse_args()
    try:
        result = run(args.action, args.source, args.input, args.pred, args.archive)
    except Invalid as exc:
        parser.exit(2, f"REFUSED: {exc}\n")
    except OSError:
        parser.exit(2, "REFUSED: local I/O error (check names, access and existing output)\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
