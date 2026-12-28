"""Read pre-tokenized IE4ML papers without silently falling back to gold."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

LABELS = (
    "DataSource", "Dataset", "DatasetGeneric", "MLModel", "MLModelGeneric",
    "Method", "ModelArchitecture", "ReferenceLink", "Task", "URL",
)
Span = tuple[int, int, str]


@dataclass
class Paper:
    sentences: list[list[str]]
    entities: list[list[Span]]
    duplicates: int


def parse_paper(row, field, *, sentence_local=False, exclusive_end=False):
    sentences = row.get("sentences")
    if not isinstance(sentences, list) or any(
        not isinstance(s, list) or not all(isinstance(t, str) for t in s)
        for s in sentences
    ):
        raise ValueError("sentences must be a list of token lists")
    groups = row.get(field) if field != "empty" else [[] for _ in sentences]
    if not isinstance(groups, list) or len(groups) != len(sentences):
        raise ValueError(f"{field} must contain one list per sentence")
    offset = duplicates = 0
    result = []
    for i, (tokens, group) in enumerate(zip(sentences, groups)):
        prefix = f"{field}[{i}]"
        if not isinstance(group, list):
            raise ValueError(f"{prefix}: expected list")
        unique = set()
        for item in group:
            if not isinstance(item, list) or len(item) != 3:
                raise ValueError(f"{prefix}: expected [begin,end,label]")
            a, b, label = item
            if type(a) is not int or type(b) is not int or not isinstance(label, str) or not label:
                raise ValueError(f"{prefix}: expected two integers and a nonempty string")
            if sentence_local:
                a, b = a + offset, b + offset
            if exclusive_end:
                b -= 1
            if not offset <= a <= b < offset + len(tokens):
                raise ValueError(f"{prefix}: [{a},{b}] outside sentence "
                                 f"[{offset},{offset + len(tokens) - 1}] or reversed")
            if field == "ner" and label not in LABELS:
                raise ValueError(f"{prefix}: unknown gold label {label!r}")
            unique.add((a, b, label))
        duplicates += len(group) - len(unique)
        result.append(sorted(unique))
        offset += len(tokens)
    return Paper(sentences, result, duplicates)


def load(path, field, **conversion):
    """Return papers keyed by document, plus the hash of exactly the bytes read."""
    papers = {}
    digest = hashlib.sha256()
    with Path(path).open("rb") as src:
        for n, line in enumerate(src, 1):
            digest.update(line)
            name = ""
            try:
                row = json.loads(line.decode("utf-8"))
                name = row.get("doc_id") if isinstance(row, dict) else None
                if not isinstance(name, str) or not name or name in papers:
                    raise ValueError("invalid or duplicate doc_id")
                papers[name] = parse_paper(row, field, **conversion)
            except ValueError as exc:
                raise ValueError(f"{path}:{n} {name!r}: {exc}") from exc
    if not papers and field != "predicted_ner":
        raise ValueError(f"{path}: no documents")
    return papers, digest.hexdigest()


def align(gold, predicted, strict=False):
    unknown = sorted(predicted.keys() - gold.keys())
    if unknown:
        raise ValueError(f"unknown predicted document(s): {unknown}")
    missing = sorted(gold.keys() - predicted.keys())
    labels = sorted({label for doc in predicted.values() for group in doc.entities
                     for _, _, label in group} - set(LABELS))
    if strict and (missing or labels):
        raise ValueError(f"missing documents: {missing}, unknown labels: {labels}")
    for name, paper in predicted.items():
        if paper.sentences != gold[name].sentences:
            raise ValueError(f"{name}: sentences differ from gold")
    return {
        "documents": len(gold), "missing_documents": missing,
        "unknown_prediction_labels": labels,
        "duplicate_predictions": sum(p.duplicates for p in predicted.values()),
        "duplicate_gold": sum(p.duplicates for p in gold.values()),
    }


def convert(papers, path):
    with Path(path).open("x", encoding="utf-8", newline="\n") as dst:
        for name, paper in papers.items():
            doc = {"doc_id": name, "sentences": paper.sentences,
                   "predicted_ner": paper.entities,
                   "predicted_rel": [[] for _ in paper.sentences]}
            dst.write(json.dumps(doc, ensure_ascii=False) + "\n")


def surface(tokens, offset, span):
    a, b, _ = span
    return tuple(t.casefold() for t in tokens[a - offset:b - offset + 1])


def training_surfaces(papers):
    seen = set()
    for paper in papers.values():
        offset = 0
        for tokens, spans in zip(paper.sentences, paper.entities):
            seen.update(surface(tokens, offset, ent) for ent in spans)
            offset += len(tokens)
    return seen
