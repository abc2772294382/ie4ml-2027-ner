"""Synthetic regression checks. No model packages required."""
import json
from pathlib import Path
from unittest import TestCase, mock

import recipe as r
import selection as s
from submission import preflight as p

FIX = Path(__file__).with_name("submission") / "fixtures"
INPUT = FIX / "synthetic.input.jsonl"
PRED = FIX / "synthetic.pred.jsonl"


def example_gold():
    docs = [json.loads(line) for line in INPUT.read_bytes().splitlines()]
    docs[0]["ner"] = [[[1, 1, "Method"], [1, 1, "Method"], [2, 2, "ModelArchitecture"]],
                      [[4, 5, "MLModel"]]]
    docs[1]["ner"] = [[[0, 1, "Task"]]]
    return docs


class TestRecipe(TestCase):
    def test_projection_rejects_nonempty_labels(self):
        src = INPUT.read_bytes()
        with mock.patch.dict(p.PINS, evaluation=(p.digest(src), 2)), \
             mock.patch.object(r, "BLIND_EVAL", p.digest(r.lines(
                 json.loads(line) for line in src.splitlines()))), \
             mock.patch.object(r, "write_new") as write:
            r.project_evaluation(INPUT, None)
            raw = write.call_args.args[1]
            with mock.patch.object(r, "read_local", return_value=raw):
                self.assertTrue(all(set(d) == {"doc_id", "sentences"}
                                    for d in r.blind(None, "evaluation")))
        annotated = r.lines(example_gold())
        with mock.patch.dict(p.PINS, evaluation=(p.digest(annotated), 2)), \
             mock.patch.object(r, "read_local", return_value=annotated), \
             self.assertRaises(p.Invalid):
            r.project_evaluation(INPUT, None)

    def test_output_drops_answers_and_uses_original_tokens(self):
        docs = example_gold()
        for d, row in zip(docs, PRED.read_bytes().splitlines()):
            d["predicted_ner"] = json.loads(row)["predicted_ner"]
        with mock.patch.object(r, "write_new") as write:
            r.dump(docs, None)
        docs = p.read_source("synthetic", INPUT.read_bytes())
        self.assertEqual(p.validate(docs, write.call_args.args[1]), p.validate(docs, PRED.read_bytes()))

    def test_partial_counts(self):
        row = s.totals(s.scores(example_gold(), PRED).values())
        self.assertEqual((row["tp"], row["predicted"], row["gold"], row["f1"]), (3, 4, 4, 0.75))

    def test_exact_matches_take_precedence(self):
        x, y, z = (0, 1, "Task"), (1, 2, "Task"), (2, 2, "Task")
        self.assertEqual(s.pair([x, y], [y, z]), {y: y})
        self.assertFalse(s.pair([x], [(0, 1, "URL")]))

    def test_earliest_epoch_tie(self):
        with mock.patch.object(s, "scores", return_value={0: s.metrics(1, 2, 1)}):
            result = s.select([], Path("."))
        self.assertEqual(result["epoch"], 1)
        self.assertFalse(result["matches_recipe"])

    def test_threshold_selection_and_guard(self):
        grid = {t: {i: s.metrics(5, 10, 10) for i in range(10)} for t in r.GRID}
        self.assertEqual(s.choose(grid, 0)["chosen"], 0.50)
        for i in range(6):
            grid[0.60][i] = s.metrics(6, 10, 10)
        choice = s.choose(grid, 0)
        self.assertEqual((choice["best_full"], choice["chosen"]), (0.60, 0.50))
        grid[0.60][6] = s.metrics(6, 10, 10)
        choice = s.choose(grid, 0)
        self.assertEqual((choice["wins"], choice["chosen"]), (7, 0.60))

    def test_replay_refuses_different_bytes(self):
        with mock.patch.object(s, "sha", side_effect=["one", "two"]), self.assertRaises(p.Invalid):
            s.calibrate([], Path("."), Path("."))

    def test_wrong_split(self):
        for name in ("validation", "evaluation"):
            with self.assertRaises(p.Invalid):
                r.blind(INPUT, name)
        with self.assertRaises(p.Invalid):
            r.labelled(INPUT, "train")
