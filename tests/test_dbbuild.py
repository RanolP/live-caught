import tempfile
import unittest
from pathlib import Path

import numpy as np

from live_caught import dbbuild as B
from live_caught.vectordb import ExternalVectorDB


class DbBuildTest(unittest.TestCase):
    def test_source_key(self):
        self.assertEqual(B.source_key("https://www.youtube.com/watch?v=AH8pNo76a-c"), "yt:AH8pNo76a-c")
        self.assertEqual(B.source_key("https://youtu.be/AH8pNo76a-c?t=3"), "yt:AH8pNo76a-c")
        self.assertEqual(B.source_key("https://www.nicovideo.jp/watch/sm12345"), "nico:sm12345")
        self.assertIsNone(B.source_key("https://example.com/x"))

    def test_model_id_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as d:
            w = Path(d) / "m.pt"
            w.write_bytes(b"weights-a")
            mid = B.model_id(w)
            w.write_bytes(b"weights-b")
            other = B.model_id(w)
            self.assertNotEqual(mid, other)
            db = ExternalVectorDB(embed_dim=4, model_id=mid)
            db.add_song("w1", np.eye(4, dtype=np.float32), np.arange(4, dtype=np.float32))
            p = Path(d) / "db.lcvdb.npz"
            db.save(p)
            self.assertEqual(ExternalVectorDB.load(p, expect_model_id=mid).model_id, mid)
            with self.assertRaises(ValueError):
                ExternalVectorDB.load(p, expect_model_id=other)

    def test_emb_store_rejects_other_model(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.npz"
            B.save_emb(p, "yt:x", "m-1", np.ones((2, 4)), np.arange(2))
            B.load_emb(p, "m-1")
            with self.assertRaises(B.ModelIdMismatch):
                B.load_emb(p, "m-2")


if __name__ == "__main__":
    unittest.main()
