"""Pinned sources and byte-level contracts for the three-epoch system."""
import hashlib
import json

from submission.preflight import LABELS, PINS, digest, read_local, read_source, require, validate

CLASSES = sorted(LABELS)
SEED = 45
EPOCH = 3
GRID = (0.45, 0.50, 0.55, 0.60, 0.65)
CUTOFF = 0.60
TRAIN = "4994234825c15576faccb376342aefb31b258d9dbb5805c64429a8517768d96a"
VALIDATION = "7b59a6565dc0cc5f90567d391740c9decbeccdde5c68cbeb09ae7d9627233a9e"
BLIND_EVAL = "f4b2bc3d637f0fbfbe06a8764df08da48feaccff80a9d3f324ba7d15c2794c13"
REFERENCE_CHECKPOINT = "613e89c7354c6e86ca6277ca95343dd95e4ac41f046b027ff369aa7add124c29"
REVISION = "24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1"
BASE_FILES = {
    "config.json": "488e7dbd68e27a38337ecb16358810da6df4226ac3b8880a0fde44bfdc37ccf0",
    "vocab.txt": "f0a650346e51ede8996710f79ba65d83fdb8da05b159f17037b74ba4e3a36c6f",
    "pytorch_model.bin": "e492944d88ac97dee6baa547671d3c526a3d067676883efb058311f4e5882e1a",
}


def sha(path):
    h = hashlib.sha256()
    require(path.is_file() and not path.is_symlink(), "regular file required")
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def check_base(base):
    require(base.is_dir() and {p.name for p in base.iterdir()} == set(BASE_FILES),
            "provide exactly the three SciBERT files")
    for name, expected in BASE_FILES.items():
        require(sha(base / name) == expected, "SciBERT file mismatch")


def labelled(path, split):
    expected, count = {"train": (TRAIN, 80), "validation": (VALIDATION, 10)}[split]
    raw = read_local(path)
    require(digest(raw) == expected, "wrong labelled split or changed file bytes")
    docs = [json.loads(line) for line in raw.splitlines()]
    require(len(docs) == len({d["doc_id"] for d in docs}) == count, "split size mismatch")
    return [{k: d[k] for k in ("doc_id", "sentences", "ner")} for d in docs]


def lines(records):
    return b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in records)


def project(docs):
    return lines(dict(doc_id=key, sentences=value) for key, value in docs.items())


def write_new(path, payload):
    with path.open("xb") as f:
        f.write(payload)


def prepare(train, validation, out):
    train_ids = {d["doc_id"] for d in labelled(train, "train")}
    docs = {d["doc_id"]: d["sentences"] for d in labelled(validation, "validation")}
    require(train_ids.isdisjoint(docs), "overlapping document IDs")
    raw = project(docs)
    read_source("validation", raw)
    write_new(out, raw)


def project_evaluation(path, out):
    raw = project(read_source("evaluation", read_local(path)))
    require(digest(raw) == BLIND_EVAL, "unexpected projection")
    write_new(out, raw)


def blind(path, split):
    raw = read_local(path)
    expected = BLIND_EVAL if split == "evaluation" else PINS["validation"][0]
    require(digest(raw) == expected, "wrong projection or split")
    docs = [json.loads(line) for line in raw.splitlines()]
    require(len(docs) == PINS[split][1] and
            all(set(d) == {"doc_id", "sentences"} for d in docs), "expected blind input")
    return docs


def dump(docs, outfile):
    source = {d["doc_id"]: d["sentences"] for d in docs}
    raw = lines(dict(doc_id=d["doc_id"], sentences=d["sentences"],
                     predicted_ner=d["predicted_ner"], predicted_rel=[[] for _ in d["sentences"]])
                for d in docs)
    validate(source, raw)
    write_new(outfile, raw)
