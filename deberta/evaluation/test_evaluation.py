"""Offline regression tests. Never read development or competition evaluation data."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest

from .data import align, convert, load, parse_paper, training_surfaces
from .matching import pair
from .report import evaluate, resample

A = "Method"
B = "Task"
TOKENS = [["a", "b", "c", "D", "e", "f"]]


def paper(groups, sentences=TOKENS):
    return parse_paper({"sentences": sentences, "predicted_ner": groups}, "predicted_ner")


def score(truth, guess, **kwargs):
    return evaluate({"doc": paper([truth])}, {"doc": paper([guess])}, **kwargs)


class MatchingTest(unittest.TestCase):
    def check_counts(self, gold, pred, partial, exact):
        report = score(gold, pred)
        for mode, tp in (("partial", partial), ("exact", exact)):
            counts = report[mode]["micro"]
            self.assertEqual((counts["tp"], counts["fp"], counts["fn"]),
                             (tp, len(set(map(tuple, pred))) - tp, len(set(map(tuple, gold))) - tp))
        return report

    def test_identity(self):
        g = [[0, 0, A], [1, 5, B], [2, 3, B]]
        self.check_counts(g, g[::-1], 3, 3)

    def test_empty(self):
        for truth, guess in [([], []), ([[0, 1, A]], []), ([], [[0, 1, A]])]:
            rep = self.check_counts(truth, guess, 0, 0)
            for key in ("precision", "recall", "f1"):
                self.assertEqual(rep["partial"]["micro"][key], 0)

    def test_wrong_type_and_case(self):
        for label in [B, "method"]:
            rep = self.check_counts([[0, 0, A]], [[0, 0, label]], 0, 0)
            self.assertEqual(rep["partial"]["by_type"][A]["fn"], 1)
            self.assertEqual(rep["partial"]["by_type"][label]["fp"], 1)
        with self.assertRaises(ValueError):
            score([[0, 0, A]], [[0, 0, "method"]], strict=True)

    def test_shared_endpoint_and_adjacent(self):
        self.check_counts([[0, 2, A]], [[2, 4, A]], 1, 0)
        self.check_counts([[0, 2, A]], [[3, 4, A]], 0, 0)

    def test_duplicate_and_same_span_multilabel(self):
        g = [[0, 0, A], [0, 0, B]]
        rep = self.check_counts(g, [g[0], g[0]], 1, 1)
        self.assertEqual(rep["input"]["duplicate_predictions"], 1)
        self.assertEqual(rep["partial"]["gold_slices"]["same_span_multi_type"]["gold"], 2)
        self.check_counts(g, g, 2, 2)

    def test_one_pred_two_gold(self):
        rep = self.check_counts([[0, 1, A], [2, 3, A]], [[1, 2, A]], 1, 0)
        self.assertEqual(rep["sensitivity"]["counts"]["gold_with_any_match"], 2)
        self.assertEqual(rep["partial"]["error_counts"]["fn"]["competing_match"], 1)

    def test_two_pred_one_gold(self):
        rep = self.check_counts([[0, 3, A]], [[0, 1, A], [2, 3, A]], 1, 0)
        self.assertEqual(rep["sensitivity"]["counts"]["pred_with_any_match"], 2)

    def test_nested_and_unseen(self):
        train = {"train": paper([[[3, 3, B]]], [["a", "b", "c", "d"]])}
        rep = score([[1, 4, A], [3, 3, A]], [[3, 3, A]], seen=training_surfaces(train))
        sl = rep["partial"]["gold_slices"]
        self.assertEqual((sl["nested"]["gold"], sl["outer"]["fn"], sl["inner"]["tp"]), (2, 1, 1))
        self.assertEqual((sl["seen"]["tp"], sl["unseen"]["fn"]), (1, 1))

    def test_greedy_vs_maximum_and_order(self):
        truth = [[0, 2, A], [2, 4, A]]
        pred = [[0, 2, A], [0, 0, A]]
        rep = self.check_counts(truth, pred, 1, 1)
        self.assertEqual(rep["sensitivity"]["max_one_to_one"]["tp"], 2)
        self.assertEqual(rep, score(truth[::-1], pred[::-1]))

    def test_maximum_against_brute_force(self):
        spans = [(a, b, A) for a in range(3) for b in range(a, 3)]
        families = [s for n in range(4) for s in itertools.combinations(spans, n)]
        for g, p in itertools.product(families, repeat=2):
            exact, greedy, diag = pair(g, p)
            self.assertLessEqual(len(exact), len(greedy))
            expected = max(k for k in range(min(len(g), len(p)) + 1)
                           if any(all(max(a, c) <= min(b, d) for (a, b, _), (c, d, _) in zip(x, y))
                                  for x in itertools.combinations(g, k)
                                  for y in itertools.permutations(p, k)))
            self.assertEqual(diag["max_one_to_one_tp"], expected)


class InputAndReportTest(unittest.TestCase):
    def test_document_isolation_and_missing(self):
        one, nil = paper([[[0, 0, A]]]), paper([[]])
        rep = evaluate({"a": one, "b": nil}, {"b": one})
        self.assertEqual(rep["input"]["missing_documents"], ["a"])
        self.assertEqual(rep["exact"]["by_document"]["a"]["fn"], 1)
        self.assertEqual(rep["partial"]["by_document"]["b"]["fp"], 1)
        self.assertEqual(rep["partial"]["micro"]["tp"], 0)
        with self.assertRaises(ValueError):
            align({"a": one}, {}, strict=True)
        with self.assertRaises(ValueError):
            align({"a": one}, {"c": one})

    def test_sentence_isolation_and_conversion(self):
        s = [["x", "x"], ["x", "x"]]
        g = paper([[[0, 0, A]], []], s)
        p = paper([[], [[2, 2, A]]], s)
        self.assertEqual(evaluate({"d": g}, {"d": p})["partial"]["micro"]["tp"], 0)
        with self.assertRaises(ValueError):
            paper([[], [[0, 0, A]]], s)
        with self.assertRaises(ValueError):
            paper([[[1, 2, A]], []], s)
        row = {"sentences": s, "predicted_ner": [[], [[0, 1, A]]]}
        self.assertEqual(parse_paper(row, "predicted_ner", sentence_local=True,
                                     exclusive_end=True), p)

    def test_gold_fallback_rejected_and_tokens_preserved(self):
        with self.assertRaises(ValueError):
            parse_paper({"sentences": TOKENS, "ner": [[]]}, "predicted_ner")
        with self.assertRaises(ValueError):
            align({"a": paper([[]])}, {"a": paper([[]], [["other"]])})

    def test_malformed(self):
        for groups in [[], [None], [[[0, 6, A]]], [[[1, 0, A]]], [[[True, 1, A]]],
                       [[[1.0, 2, A]]], [[[0, 1, None]]], [[[0, 1, A, 0.9]]]]:
            with self.assertRaises(ValueError):
                paper(groups)

    def test_micro_paired_and_seed(self):
        g = {"a": paper([[[0, 0, A]]]), "b": paper([[[i, i, A] for i in range(3)]])}
        rep = evaluate(g, {"a": g["a"]})
        self.assertAlmostEqual(rep["partial"]["micro"]["f1"], 0.4)
        base = evaluate(g, {})
        ci = resample(rep, base, 100, 42)
        self.assertEqual(ci, resample(rep, base, 100, 42))
        self.assertEqual(ci["partial"]["delta_f1"], 0.4)
        self.assertEqual(ci["partial"]["delta_f1_ci95"], [0, 1])
        self.assertEqual(resample(rep, rep, 100, 9)["exact"]["delta_f1_ci95"], [0, 0])

    def test_paper_lengths_and_leave_one_out(self):
        small = paper([[[0, 0, A]]])
        large = paper([[[i, i, A] for i in range(3)]])
        g = {"a": small, "b": large, "c": small}
        candidate = evaluate(g, {"b": large})
        baseline = evaluate(g, {"a": small})
        row = baseline["exact"]["by_document"]["b"]
        self.assertEqual((row["sentences"], row["tokens"], row["raw_gold"], row["gold"]),
                         (1, 6, 3, 3))
        comparison = resample(candidate, baseline, 0, 42)["partial"]
        self.assertEqual(comparison["delta_by_document"], {"a": -1, "b": 1, "c": 0})
        self.assertEqual(comparison["leave_one_out_delta_f1"],
                         {"a": 6/7, "b": -2/3, "c": 6/7 - 2/5})
        self.assertEqual(comparison["leave_one_out_range"], [-2/3, 6/7])
        single = evaluate({"a": small}, {})
        self.assertIsNone(resample(single, single, 0, 0)["partial"]["leave_one_out_range"])

    def test_load_and_protect(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            target = Path(tmp) / "out.jsonl"
            docs = {"a": paper([[[0, 0, B]]])}
            convert(docs, target)
            self.assertEqual(load(target, "predicted_ner")[0], docs)
            with self.assertRaises(FileExistsError):
                convert(docs, target)
            target.write_bytes(target.read_bytes() * 2)
            with self.assertRaisesRegex(ValueError, "duplicate doc_id"):
                load(target, "predicted_ner")
