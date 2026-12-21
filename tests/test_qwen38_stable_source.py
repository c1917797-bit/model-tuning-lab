"""CPU-only checks. Never import accelerator code, run a job or acquire a lease."""
import hashlib
import importlib.util
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "projects/qwen38-stable30-20261221"


class StableSourceTests(unittest.TestCase):
    def test_build_inputs(self):
        names = set()
        for row in (ROOT / "ascend/sources.sha256").read_text().splitlines():
            digest, name = row.split("  ", 1)
            path = ROOT / name
            self.assertTrue(path.resolve(strict=True).is_relative_to(ROOT.resolve()))
            self.assertNotIn(name, names)
            names.add(name)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest, name)
        self.assertTrue({"ascend/state_v2.cpp", "ascend/norm_tiled.cpp", "ascend/qkv.cpp",
                         "norm30/q38_pair30.cpp", "fix/launch.cpp"} <= names)
        self.assertEqual((ROOT/"norm23/q38_add5120.cpp").read_bytes(),
                         (ROOT/"n40/q38_add5120.cpp").read_bytes())

    def test_runtime_sources_and_disabled_worker(self):
        for path in ROOT.rglob("*.py"):
            if not any(k in path.parts for k in ("results", "cache", "logs")):
                compile(path.read_bytes(), str(path), "exec")
        before = list(sys.meta_path)
        with patch.dict(os.environ, {"Q38_MODE": "", "Q38_ENABLE": "0"}):
            runpy.run_path(str(ROOT / "env_six/sitecustomize.py"))
        self.assertEqual(sys.meta_path, before)

    def test_reject_implicit_entry(self):
        for mode in ("", "0"):
            with patch.dict(os.environ, {"Q38_ENABLE": mode}), patch.object(
                    sys, "argv", ["execute-fast.py", "candidate"]), patch("os.execv") as launch:
                with self.assertRaises(SystemExit):
                    runpy.run_path(str(ROOT / "execute-fast.py"))
                launch.assert_not_called()

    def test_frozen_sources(self):
        self.assertEqual(hashlib.sha256((ROOT/"cross_tp_fast.py").read_bytes()).hexdigest(),
                         "0adfb9a64b32bd9dfeabd1022d04422dbfb945ae088a819b0c644222ba0ce3d9")
        # A rebuilt bridge and hashed source files belong to a new receipt.
        path = ROOT / "bench/receipt_stable30.py"
        spec = importlib.util.spec_from_file_location("stable_receipts", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        env = dict.fromkeys(("Q38_"+k for k in (
            "BATCH BIND COPY_LARGE COPY_SMALL DETAIL EDGES HEADNORM L2_1 L2_32 LONG_GATE "
            "LONG_OUTPUT LONG_PROMPT LONG_REPEATS LOOKAHEAD NORM23 PARTS POST PRIOR "
            "PROFILE_STEP SIX SMALLTAIL TAIL TP_CHUNK TP_FAST TP_IMPL TP_MIN TP_PROJ WIDE"
        ).split()), "1")
        env.update(Q38_TP_IMPL="cross", Q38_TP_FAST="wave", Q38_NORM23="two", Q38_POST="2")
        original = mod.sha

        def without_binaries(f):
            return "0"*64 if f.suffix in (".o", ".so") else original(f)

        with patch.dict(os.environ, dict(env, Q38_EXTRA_PRIVATE="exclude"), clear=True), \
                patch.object(mod, "sha", without_binaries):
            result = mod.ident()
        self.assertEqual(result["configuration"], env)
        for key in ["cross_tp_fast.py", "gdn30.py", "pipe_flow.py", "bench/check23.py"]:
            self.assertEqual(result["files"][key], original(ROOT / key))


if __name__ == "__main__":
    unittest.main()
