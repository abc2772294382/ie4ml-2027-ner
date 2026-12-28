"""IE4ML NER only. Canonical output is rebuilt from allowlisted fields."""
import hashlib
import io
import json
import zipfile
from pathlib import Path

# IDs and tokens in a prediction are copied only from a trusted source.
# Only the exact source files are accepted.
PINS = {
    "synthetic": ("21c62d3e930128bc6319e3c590156ae177f46d0c99893c1f571cfa93e538968c", 2),
    "validation": ("0e19cb3b07b7a12085ff4072b4e2cc1db60eb3bab42ede86c19a24e81e3eb5fc", 10),
    "evaluation": ("cd8b2040178877f1a9a7d31f83f52a50e36d6fc5072ad6135470a72b4ca1e74c", 20),
}
LABELS = frozenset(("DataSource", "Dataset", "DatasetGeneric", "MLModel", "MLModelGeneric",
                    "Method", "ModelArchitecture", "ReferenceLink", "Task", "URL"))
SOURCE_FIELDS = {"doc_id", "sentences", "ner", "relations", "clusters", "doc_token_spans"}
PRED_FIELDS = {"doc_id", "sentences", "predicted_ner", "predicted_rel"}
LIMIT = 64 * 1024 * 1024
MEMBER = "predictions.jsonl"


class Invalid(ValueError):
    """Do not include file contents, paths or untrusted strings in errors."""


def require(condition, message):
    if not condition:
        raise Invalid(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_local(path):
    path = Path(path)
    require(not path.is_symlink() and path.is_file(), "regular file required")
    require(path.stat().st_size <= LIMIT, "file too large")
    with path.open("rb") as stream:
        raw = stream.read(LIMIT + 1)
    require(len(raw) <= LIMIT, "file too large")
    return raw


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def bad_number(_):
    raise Invalid("non-integer or non-finite number")


def rows(raw):
    try:
        text = raw.decode("utf-8").replace("\r\n", "\n")
    except UnicodeDecodeError:
        raise Invalid("invalid UTF-8") from None
    require(not text.startswith("\ufeff") and "\r" not in text, "BOM or stray CR")
    ids = set()
    for line_no, line in enumerate(text.removesuffix("\n").split("\n"), 1):
        where = f"line {line_no}: "
        try:
            row = json.loads(line, object_pairs_hook=unique_object,
                             parse_constant=bad_number, parse_float=bad_number)
        except Invalid as exc:
            raise Invalid(where + str(exc)) from None
        except (ValueError, RecursionError):
            raise Invalid(where + "invalid JSON or blank line") from None
        require(type(row) is dict, where + "expected document")
        doc_id = row.get("doc_id")
        require(type(doc_id) is str and doc_id.strip(), where + "invalid doc_id")
        require(doc_id not in ids, where + "duplicate doc_id")
        ids.add(doc_id)
        yield where, doc_id, row


def read_source(source, raw):
    pin = PINS.get(source)
    require(pin is not None, "unknown source or unverified Evaluation input")
    require(digest(raw) == pin[0], "unrecognized input SHA-256 for this source")
    docs = {}
    for where, doc_id, row in rows(raw):
        require(row.keys() <= SOURCE_FIELDS, where + "unknown input field")
        sentences = row.get("sentences")
        require(type(sentences) is list and sentences and all(
            type(s) is list and all(type(t) is str for t in s) for s in sentences
        ), where + "invalid token lists")
        for key in ("ner", "relations", "clusters"):
            require(row.get(key, []) in ([], [[] for _ in sentences]), where + "nonempty annotations")
        if "doc_token_spans" in row:
            spans = row["doc_token_spans"]
            require(type(spans) is list and len(spans) == sum(map(len, sentences)) and all(
                type(p) is list and len(p) == 2 and type(p[0]) is int and type(p[1]) is int
                and 0 <= p[0] <= p[1] for p in spans
            ), where + "invalid character offsets")
        docs[doc_id] = sentences
    require(len(docs) == pin[1], "pinned document count mismatch")
    return docs


def check_entities(row, sentences, where):
    ner, rel = row["predicted_ner"], row["predicted_rel"]
    require(type(ner) is list and len(ner) == len(sentences), where + "predicted_ner length")
    require(rel == [[] for _ in sentences], where + "NER only: one empty relation list per sentence")
    groups = []
    offset = 0
    for index, (group, tokens) in enumerate(zip(ner, sentences)):
        prefix = where + f"sentence {index}: "
        require(type(group) is list, prefix + "expected entity list")
        unique = set()
        for item in group:
            require(type(item) is list and len(item) == 3, prefix + "expected [begin,end,label]")
            begin, end, label = item
            require(type(begin) is int and type(end) is int, prefix + "integer token offsets required")
            require(offset <= begin <= end < offset + len(tokens), prefix + "outside sentence or reversed")
            require(type(label) is str and label in LABELS, prefix + "unknown entity label")
            triple = (begin, end, label)
            require(triple not in unique, prefix + "duplicate entity")
            unique.add(triple)
        groups.append(sorted(unique))
        offset += len(tokens)
    return groups


def validate(docs, raw):
    predictions = {}
    for where, doc_id, row in rows(raw):
        require(row.keys() == PRED_FIELDS, where + "exactly four prediction fields required")
        require(doc_id in docs, where + "unknown document")
        require(row["sentences"] == docs[doc_id], where + "sentence or token mismatch")
        predictions[doc_id] = check_entities(row, docs[doc_id], where)
    require(docs.keys() == predictions.keys(), "missing documents")
    return predictions


def canonical(docs, predictions):
    output = io.BytesIO()
    for doc_id, sentences in docs.items():
        row = dict(doc_id=doc_id, sentences=sentences, predicted_ner=predictions[doc_id],
                   predicted_rel=[[] for _ in sentences])
        output.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    return output.getvalue()


def make_zip(payload):
    output = io.BytesIO()
    member = zipfile.ZipInfo(MEMBER, date_time=(1980, 1, 1, 0, 0, 0))
    member.create_system = 3
    member.external_attr = 0o100644 << 16
    with zipfile.ZipFile(output, "w", allowZip64=False) as archive:
        archive.writestr(member, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    result = output.getvalue()
    with zipfile.ZipFile(io.BytesIO(result)) as archive:
        require(archive.namelist() == [MEMBER] and archive.read(MEMBER) == payload,
                "ZIP round trip failed")
    return result


def verify_archive(path, expected):
    # Never extract or decompress an untrusted ZIP. Equality with the rebuilt
    # single-member archive also excludes aliases, comments, padding and extras.
    require(path.name == "predictions.zip", "expected predictions.zip")
    require(read_local(path) == expected, "ZIP layout, metadata or payload differs from canonical archive")


def private_output(path):
    require(path.name == "predictions.zip", "invalid archive name")
    require(not path.parent.is_symlink(), "invalid directory")
    require(path.parent.is_dir() and not path.exists() and not path.is_symlink(),
            "output directory missing or archive already exists")


def run(action, source, input_path, pred_path, archive=None):
    require(action in {"check", "pack", "verify"}, "unknown action")
    require(PINS.get(source) is not None, "unknown source or unverified Evaluation input")
    require(action == "check" or source != "validation", "validation is check-only")
    need_file = action == "verify" or (action == "pack" and source == "evaluation")
    require((archive is not None) == need_file, "unexpected or missing --archive")
    if action == "pack" and source == "evaluation":
        private_output(Path(archive))
    inputs = read_local(input_path)
    docs = read_source(source, inputs)
    raw = read_local(pred_path)
    predictions = validate(docs, raw)
    entities = sum(len(group) for groups in predictions.values() for group in groups)
    report = dict(action=action, source=source, documents=len(docs), sentences=sum(map(len, docs.values())),
                  entities=entities, input_sha256=digest(inputs), prediction_sha256=digest(raw),
                  written=False, submitted=False)
    if action == "check":
        return report
    require(entities > 0, "empty run: packaging refused")
    payload = canonical(docs, predictions)
    expected = make_zip(payload)
    report.update(member=MEMBER, member_sha256=digest(payload), zip_sha256=digest(expected),
                  zip_bytes=len(expected))
    if action == "pack" and source == "synthetic":
        return report  # absolutely no artifact on disk
    path = Path(archive)
    if action == "pack":
        require(source == "evaluation", "invalid output")
        with path.open("xb") as stream:
            stream.write(expected)
        report["written"] = True
    verify_archive(path, expected)
    return report
