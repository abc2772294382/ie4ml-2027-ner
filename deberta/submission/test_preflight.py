"""Only fictional text. No training, validation, live inputs or network required."""
import io
import json
from pathlib import Path
from unittest import TestCase, mock
import zipfile

from submission import preflight as p

FIXTURES = Path(__file__).with_name("fixtures")
INPUT = FIXTURES / "synthetic.input.jsonl"
PRED = FIXTURES / "synthetic.pred.jsonl"


def encode(rows):
    return b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rows)


def archive(entries, comment=b""):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, content in entries:
            z.writestr(name, content)
        z.comment = comment
    return out.getvalue()


class PreflightTest(TestCase):
    def setUp(self):
        self.inputs = INPUT.read_bytes()
        self.pred = PRED.read_bytes()
        self.docs = p.read_source("synthetic", self.inputs)
        self.records = [json.loads(line) for line in self.pred.splitlines()]

    def reject(self, reason):
        with self.assertRaisesRegex(p.Invalid, reason):
            p.validate(self.docs, encode(self.records))

    def test_nested_multi_type_and_document_offset(self):
        predictions = p.validate(self.docs, self.pred)
        first, second = predictions["SYNTHETIC-a"]
        self.assertEqual(first, [(1, 2, "MLModelGeneric"), (1, 2, "Method"), (2, 2, "ModelArchitecture")])
        self.assertEqual(second, [(4, 4, "MLModel")])
        self.assertEqual(predictions["SYNTHETIC-b"], [[]])

    def test_crossing_and_all_ten_types_are_legal(self):
        self.assertEqual(len(p.LABELS), 10)
        self.records[0]["predicted_ner"][0] = [[0, 1, t] for t in p.LABELS] + [[1, 3, "Method"]]
        self.assertEqual(len(p.validate(self.docs, encode(self.records))["SYNTHETIC-a"][0]), 11)

    def test_deterministic_utf8_root_and_fields(self):
        a = p.canonical(self.docs, p.validate(self.docs, self.pred))
        self.records[0]["predicted_ner"][0].reverse()
        changed = encode(reversed(self.records)).replace(b"\n", b"\r\n")
        b = p.canonical(self.docs, p.validate(self.docs, changed))
        self.assertEqual(p.make_zip(a), p.make_zip(b))
        with zipfile.ZipFile(io.BytesIO(p.make_zip(a))) as z:
            self.assertEqual(z.namelist(), ["predictions.jsonl"])
            self.assertEqual(z.read(p.MEMBER), a)
            self.assertEqual(z.comment, b"")
            self.assertEqual(z.infolist()[0].compress_type, zipfile.ZIP_DEFLATED)
        self.assertIn("Δ".encode(), a)
        self.assertEqual([set(json.loads(line)) for line in a.splitlines()], [p.PRED_FIELDS] * 2)

    def test_encoding_json_keys_and_blank_lines(self):
        samples = [b"\xef\xbb\xbf" + self.pred, b"\xff", b"{", b"", self.pred + b"\n",
                   self.pred.replace(b"{", b'{"doc_id":"other",', 1), b"null", b"NaN",
                   b'{"nested":{"x":0,"x":1}}', b'{"x": Infinity}', self.pred.replace(b"\n", b"\r")]
        for index, raw in enumerate(samples):
            with self.subTest(index=index), self.assertRaises(p.Invalid):
                p.validate(self.docs, raw)

    def test_duplicate_and_missing_docs(self):
        missing = self.records.pop()
        self.reject("missing documents")
        self.records.extend([missing, missing])
        self.reject("duplicate doc_id")

    def test_unknown_id_private_value_not_echoed(self):
        self.records[0]["doc_id"] = "PRIVATE_SENTINEL"
        with self.assertRaises(p.Invalid) as caught:
            p.validate(self.docs, encode(self.records))
        self.assertNotIn("PRIVATE_SENTINEL", str(caught.exception))

    def test_extra_gold_or_private_fields_missing_predictions(self):
        for key in ("ner", "relations", "clusters", "gold", "answer", "annotator", "email", "token", "path"):
            self.records[0][key] = "PRIVATE_SENTINEL"
            self.reject("four prediction fields")
            del self.records[0][key]
        del self.records[0]["predicted_rel"]
        self.reject("four prediction fields")

    def test_modified_tokens_and_retokenization(self):
        self.records[0]["sentences"][0][0] = "a"
        self.reject("token mismatch")
        self.records[0]["sentences"][0] = ["A tiny", "net", "."]
        self.reject("token mismatch")

    def test_sentence_arrays(self):
        for rel in ([], [[]], [[1], []], [[], [], []], None):
            self.records[0]["predicted_rel"] = rel
            self.reject("one empty relation")
        self.records[0]["predicted_rel"] = [[], []]
        for bad in ([], None, [[], [], []], [None, []], [1, 2]):
            self.records[0]["predicted_ner"] = bad
            self.reject("length|entity list")

    def test_duplicate_triple(self):
        self.records[0]["predicted_ner"][0].append([1, 2, "Method"])
        self.reject("duplicate entity")

    def test_inclusive_bounds_local_offsets_and_cross_sentence(self):
        for start, end in ((0, 0), (-1, 4), (3, 4), (5, 4), (4, 7), (7, 7), (100, 150)):
            self.records[0]["predicted_ner"][1] = [[start, end, "Method"]]
            self.reject("outside sentence")
        self.records[0]["predicted_ner"][1] = [[4, 6, "Method"]]
        p.validate(self.docs, encode(self.records))

    def test_label_types_and_entity_shape(self):
        for bad in ([0, 1, "method"], [1, 1, " URL"], [False, 2, "Task"], [0, True, "URL"],
                    [1.0, 1, "Task"], ["1", 1, "Task"], [0, 1, []], [2, 2, None], [1, 2], {}):
            self.records[0]["predicted_ner"][0] = [bad]
            self.reject("label|integer|expected")

    def test_empty_is_check_only(self):
        self.records[0]["predicted_ner"] = [[], []]
        with mock.patch.object(p, "read_local", side_effect=[self.inputs, encode(self.records)] * 2):
            self.assertEqual(p.run("check", "synthetic", INPUT, PRED)["entities"], 0)
            with self.assertRaisesRegex(p.Invalid, "empty run"):
                p.run("pack", "synthetic", INPUT, PRED)

    def test_unknown_digests_validation_formal_and_submit_refused(self):
        for source in ("validation", "evaluation", "train", "development", None):
            with self.assertRaises(p.Invalid):
                p.run("pack", source, INPUT, PRED, Path("predictions.zip"))
        for action in ("submit", "upload"):
            with self.assertRaises(p.Invalid):
                p.run(action, "synthetic", INPUT, PRED)
        with self.assertRaisesRegex(p.Invalid, "SHA-256"):
            p.read_source("synthetic", self.inputs + b" ")
        with self.assertRaisesRegex(p.Invalid, "SHA-256"):
            p.read_source("validation", self.inputs)
        with self.assertRaisesRegex(p.Invalid, "SHA-256"):
            p.run("check", "evaluation", INPUT, PRED)
        with self.assertRaises(p.Invalid):
            p.run("pack", "synthetic", INPUT, PRED, Path("predictions.zip"))

    def test_output_is_private_and_cannot_overwrite(self):
        with self.assertRaises(p.Invalid):
            p.private_output(FIXTURES / "missing-directory" / "predictions.zip")
        with self.assertRaises(p.Invalid):
            p.private_output(Path("sample.zip"))
        with mock.patch.object(Path, "exists", return_value=True), self.assertRaises(p.Invalid):
            p.private_output(FIXTURES / "predictions.zip")

    def test_zip_cli_verification_compares_exact_bytes(self):
        expected = p.make_zip(p.canonical(self.docs, p.validate(self.docs, self.pred)))
        with mock.patch.object(p, "read_local", side_effect=[self.inputs, self.pred, expected]):
            report = p.run("verify", "synthetic", INPUT, PRED, Path("predictions.zip"))
        self.assertFalse(report["written"])
        self.assertEqual(report["zip_sha256"], p.digest(expected))

    def test_pinned_source_still_rejects_annotations(self):
        for key, value in (("ner", [[[1, 1, "Method"]], []]), ("relations", [[1], []]),
                           ("clusters", [[2]]), ("notes", "private"), ("doc_token_spans", [])):
            items = [json.loads(line) for line in self.inputs.splitlines()]
            items[0][key] = value
            blob = encode(items)
            with mock.patch.dict(p.PINS, synthetic=(p.digest(blob), 2)), self.assertRaises(p.Invalid):
                p.read_source("synthetic", blob)
        with mock.patch.dict(p.PINS, synthetic=(p.digest(self.inputs), 3)), self.assertRaises(p.Invalid):
            p.read_source("synthetic", self.inputs)

    def test_zip_must_be_canonical_no_hidden_bytes(self):
        payload = p.canonical(self.docs, p.validate(self.docs, self.pred))
        expected = p.make_zip(payload)
        path = Path("predictions.zip")
        with mock.patch.object(p, "read_local", return_value=expected):
            p.verify_archive(path, expected)
            with self.assertRaises(p.Invalid):
                p.verify_archive(Path("sample.zip"), expected)
        member = (p.MEMBER, payload)
        for bad in (archive([("folder/" + p.MEMBER, payload)]), archive([("../" + p.MEMBER, payload)]),
                    archive([("other.jsonl", payload)]), archive([member, (".env", b"data")]),
                    archive([member], b"private"), archive([member, ("answers.json", b"{}")]),
                    p.make_zip(payload + b"\n"), expected + b"trailer", expected[:-5], b"not a zip"):
            with mock.patch.object(p, "read_local", return_value=bad), self.assertRaises(p.Invalid):
                p.verify_archive(path, expected)

    def test_memory_only(self):
        result = p.run("pack", "synthetic", INPUT, PRED)
        self.assertFalse(result["written"] or result["submitted"])
        self.assertEqual((result["documents"], result["sentences"], result["entities"]), (2, 3, 4))
