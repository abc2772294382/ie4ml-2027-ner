"""Only generated toy inputs are used in these tests."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from token_ner.folds import digest,split
from token_ner.tags import LABELS,segments,B,L,U
from .assets import sha
from .data import check_unlabeled,disconnected,groups,save
from .evidence import Evidence,publish


class Pipeline(unittest.TestCase):
    def test_groups_and_projection(self):
        rows=[dict(doc_id=str(i),sentences=[[str(i)]],ner=[[]]) for i in range(80)]
        g=groups(rows)
        for i in range(4):
            tr,held=split(rows,g,i)
            disconnected(tr,held)
            self.assertTrue(all(set(d)=={"doc_id","sentences"} for d in held))
        with self.assertRaises(AssertionError):
            disconnected(rows,[dict(doc_id="extra",sentences=rows[0]["sentences"])])
        self.assertEqual(len(check_unlabeled(rows)),80)
        with self.assertRaises(AssertionError):
            check_unlabeled([dict(rows[0],ner=[[[0,0,"Method"]]])])

    def test_publish_two_decoders(self):
        d=dict(doc_id="toy",sentences=[["a","b","c"]])
        logits=np.zeros((3,20,5),np.float32)
        logits[0,0,B]=logits[1,0,L]=2.
        logits[2,0,U]=.25
        labels=segments([d],[logits])[0]
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            save(root/"predictions.jsonl",[dict(d,predicted_ner=[sorted(labels[0])],predicted_rel=[[]])])
            np.savez_compressed(root/"predictions.npz",labels=np.array(LABELS),lengths=np.array([3]),
                                tags=np.array(list("OBILU")),logits=logits)
            meta=dict(labels=LABELS,selection="fixed_epoch_3",seed=45,threshold=0,epochs=3,
                      training_ids=[],scoring_ids=["toy"],scoring_tokens_sha256=digest([d]),
                      full_sha256=sha(root/"predictions.npz"),prediction_sha256=sha(root/"predictions.jsonl"))
            (root/"config.json").write_text(json.dumps(meta))
            publish(root)
            self.assertEqual(len((root/"READY.sha256").read_text().splitlines()),8)
            with np.load(root/"short.npz") as z:
                self.assertEqual(len(z["coords"]),2)
            with np.load(root/"fixed05.npz") as z:
                self.assertEqual(len(z["coords"]),1)
            self.assertEqual(Evidence(root).score(0,0,0,1,0),2.)
