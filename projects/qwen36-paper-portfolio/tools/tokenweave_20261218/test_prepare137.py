"""Exercise the exact mixed diagnostic entry offline with synthetic metadata."""
from pathlib import Path
import json
import tempfile
import unittest
import prepare137 as build


class Prepare(unittest.TestCase):
    def test_materialize(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)/"tw137-qual.fixture"
            d.mkdir()
            build.generate(d)
            body = (d/"quality137.py").read_text()
            compile(body, "quality137.py", "exec")
            self.assertIn("batch = scored + extra", body)
            self.assertIn("prompts[2:28]", body)
            self.assertIn('score_frozen_smoke=False', body)
            relay = (d/"relay137.sh").read_text()
            self.assertIn("tw136-qual.c49QN4Db/relay136/exit", relay)
            self.assertIn("quality137.py", relay)
            for name in ("smoke57.py", "score57.py", "he57.py", "launch.sha256"):
                (d/name).write_text("fixture")
            out = Path(tmp)/"grading"
            out.mkdir()
            plan = dict(prompts=853106, wave="ab"*32, rows=32, score_cases=6, formal=False)
            (d/"plan.json").write_text(json.dumps(plan))
            build.graders(d, out)
            score = (out/"score137.py").read_text()
            compile(score, "score137.py", "exec")
            self.assertIn('STAGE = "tw137-qual.fixture"', score)
            self.assertIn('tw137-q1', score)
            self.assertNotIn("tw136-q1", score)
            self.assertIn(build.digest(out/"launch.sha256"), (out/"grade137.sh").read_text())
            self.assertNotIn("relay136/", (out/"grade137.sh").read_text())
            self.assertIn("relay137/identity", (out/"grade137.sh").read_text())
            with self.assertRaises(FileExistsError):
                build.generate(d)

    def test_reject_short_wave(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)/"tw137-qual.fixture"
            stage.mkdir()
            (stage/"plan.json").write_text(json.dumps(dict(prompts=76319)))
            with self.assertRaises(ValueError):
                build.graders(stage, Path(tmp))


if __name__ == "__main__":
    unittest.main()
