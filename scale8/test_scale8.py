"""Only synthetic data and public model metadata are used here."""
from types import SimpleNamespace
import unittest

from qwen_ner import assets
from qwen_ner.test_portable import Pipeline
from qwen_ner.test_roles import Scores
from run_scale8 import LOCK, REV, REPO, inventory, use_scale8


class Scale(unittest.TestCase):
    def test_public_inventory(self):
        self.assertEqual(assets.sha(LOCK),
            "ab426f0586b12c4e2bf00d8959f4a10f4f22ca3b1ee0ed0cace898ec8dc70785")
        self.assertEqual(inventory(assets.LOCK)["revision"], REV)
        self.assertNotEqual(assets.REV, REV)

    def test_local_binding(self):
        old, new = object(), object()
        module = SimpleNamespace(Recognizer=old, LOCK=assets.LOCK, REV=assets.REV, REPO=assets.REPO)
        with self.assertRaisesRegex(RuntimeError, "toy"):
            with use_scale8(module, new):
                self.assertIs(module.Recognizer, new)
                self.assertEqual((module.LOCK,module.REV,module.REPO), (LOCK,REV,REPO))
                raise RuntimeError("toy")
        self.assertIs(module.Recognizer, old)
        self.assertEqual((module.LOCK,module.REV,module.REPO), (assets.LOCK,assets.REV,assets.REPO))


if __name__ == "__main__":
    unittest.main()
