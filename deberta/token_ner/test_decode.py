import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .project import project
from .decode import decode
from .tags import C,LABELS,B,L,U


class FrozenTest(unittest.TestCase):
    def test_blind(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            doc=dict(doc_id="synthetic",sentences=[["a","b"],["c"]],ner=[[],[]],relations=[[],[]])
            src=root/"test.jsonl"
            dst=root/"blind.jsonl"
            for wrong in (True,False):
                doc["ner"][1]=[[2,2,LABELS[0]]] if wrong else []
                src.write_bytes(json.dumps(doc).encode())
                digest=hashlib.sha256(src.read_bytes()).hexdigest()
                with self.assertRaises(ValueError):
                    project(src,dst,"bad")
                if wrong:
                    with self.assertRaises(ValueError):
                        project(src,dst,digest)
                else:
                    project(src,dst,digest)
            assert set(json.loads(dst.read_bytes()))=={"doc_id","sentences"}
            z=np.zeros((3,C,5),np.float32)
            z[0,0,B],z[1,0,L]=.25,1.
            z[2,0,U]=.5
            z[2,2,U]=.51
            np.savez_compressed(root/"ex.npz",logits=z,labels=LABELS,tags=list("OBILU"),lengths=[3])
            path=root/"out.jsonl"
            decode(dst,root/"ex.npz",path,.5)
            pred=json.loads(path.read_bytes())
            self.assertEqual(pred["predicted_ner"],[[[0,1,LABELS[0]]],[[2,2,LABELS[1]]]])
            self.assertEqual(pred["predicted_rel"],[[],[]])
            with self.assertRaises(FileExistsError):
                decode(dst,root/"ex.npz",path,.5)
            with self.assertRaises(AssertionError):
                decode(src,root/"ex.npz",root/"bad.jsonl",.5)
