"""Entry-point contract for the wheel, independent of the model test harness."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from test242 import WH


class UserInstall(unittest.TestCase):
    def test_one_extra_plugin_only(self):
        for limit in [33280, 66048]:
            class Worker:
                model_config = NS(max_model_len=limit, hf_text_config=NS(hidden_size=5120, num_hidden_layers=64))
                vllm_config = NS(parallel_config=NS(tensor_parallel_size=4),
                                 scheduler_config=NS(max_num_batched_tokens=8064, max_num_seqs=32))
                use_v2_model_runner = False

                def init_device(self, arg):
                    return arg

            with self.subTest(limit=limit), patch.object(sys, "path", [str(WH), *sys.path]), \
                    patch.dict(sys.modules, {"vllm_ascend.worker.worker":NS(NPUWorker=Worker)}), \
                    patch.dict(os.environ, {}, clear=True):
                import q38_weave as p
                self.assertIn(WH.name, p.__file__)
                native = Worker.init_device
                for setting in (None, "ascend", "ascend,q38_weave_other"):
                    if setting:
                        os.environ["VLLM_PLUGINS"] = setting
                    p.register()
                    self.assertIs(Worker.init_device, native)
                os.environ["VLLM_PLUGINS"] = "ascend,q38_weave"
                with patch.object(p, "_activate") as activate:
                    p.register()
                    p.register()
                    self.assertIs(Worker.init_device.__wrapped__, native)
                    self.assertEqual(Worker().init_device("pass-through"), "pass-through")
                    self.assertEqual(Worker().init_device(0), 0)
                    activate.assert_called_once_with(limit)
                    Worker.model_config.max_model_len = 99328 - limit
                    with self.assertRaises(RuntimeError):
                        Worker().init_device(1)

    @unittest.skipUnless(os.name == "posix", "private POSIX directory modes")
    def test_default_private_logs(self):
        with patch.object(sys, "path", [str(WH), *sys.path]), patch.dict(sys.modules), \
                patch.dict(os.environ), tempfile.TemporaryDirectory() as root:
            import q38_weave as p
            from q38_weave import tw_live
            for key in ("Q38_WEAVE_MODE", "Q38_WEAVE_DIR"):
                os.environ.pop(key, None)
            with patch.object(p.tempfile, "mkdtemp", return_value=root), \
                    patch.object(tw_live, "install") as install, patch("builtins.print"):
                p._activate(66048)
                install.assert_called_once_with(extended=True)
                self.assertEqual(os.environ["Q38_WEAVE_MODE"], "measure")
                folder = Path(os.environ["Q38_WEAVE_DIR"])
                self.assertEqual(folder, Path(root).resolve()/"q38_weave")
                self.assertTrue(folder.is_dir())
                self.assertEqual(folder.stat().st_mode & 0o077, 0)
