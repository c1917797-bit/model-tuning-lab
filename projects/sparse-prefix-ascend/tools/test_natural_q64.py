"""Small synthetic unit tests, no model, external dataset or NPU."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import natural_q64 as q


class UnicodeTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        class Encoded:
            ids = list(map(ord, text))
            offsets = [(i, i+1) for i in range(len(text))]
            def __len__(self):
                return len(self.ids)
        return Encoded()


class NaturalTests(unittest.TestCase):
    def test_only_context_is_trimmed_in_source_order(self):
        rows = [dict(_id=str(i), context=s, question="问题？")
                for i, s in enumerate(("短", "abcdefghijkl", "原始段落", "另一个长文档"))]
        args = (rows, UnicodeTokenizer(), "〈{context}〉{question}")
        prompts, meta, info = q.select(*args, length=9, count=2)
        self.assertEqual(["".join(map(chr, p)) for p in prompts], ["〈abcd〉问题？", "〈原始段落〉问题？"])
        self.assertEqual([r["source_index"] for r in meta], [1, 2])
        self.assertEqual(info["skipped"]["short"], 1)
        with self.assertRaises(ValueError):
            q.select(*args, length=9, count=4)

    def test_overlap_excludes_self_and_warmup_kv(self):
        a = [1] * 128
        rows = [a + [n] for n in (1, 2, 3)] + [[5] * 129]
        stats = q.overlaps([rows[-1]], rows)
        self.assertEqual(stats["timed_nearest_peer_histogram"], {128: 3, 0: 1})
        self.assertEqual(stats["timed_best_warmup_histogram"], {0: 3, 129: 1})
        self.assertEqual(stats["ideal_duplicate_timed_rows"], {128: 256, 896: 0})

    def test_private_artifacts_never_replace_existing_files(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "new"
            summary = {}
            q.store_private(output, {"requests": [[1]]}, [{"source_id": "private"}], summary)
            self.assertEqual(q.digest((output/"frozen.json").read_bytes()), summary["frozen.json_sha256"])
            self.assertNotIn("private", json.dumps(summary))
            if os.name == "posix":
                for target in [output, *output.iterdir()]:
                    self.assertFalse(target.stat().st_mode & 0o077)
            with self.assertRaises(FileExistsError):
                q.store_private(output, {}, [], {})


if __name__ == "__main__":
    unittest.main()
