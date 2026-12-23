"""S102 observer contracts without an accelerator or private receipts."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import slots102


def need(ok,label):
    if not ok:
        raise ValueError(label)


class Observer(TestCase):
    def setUp(self):
        self.ns={"_need41":need,"_sha41":sha256,"_json41":json}
        exec(slots102.LIVE,self.ns)

    def test_only_mixed_target(self):
        ctx=NS(cudagraph_runtime_mode=NS(name="NONE"))
        rows=[["x",32769,2],["y",16384,7168]]
        eligible=self.ns["_mixed102"]
        self.assertTrue(eligible(ctx,rows))
        self.assertFalse(eligible(ctx,rows[:1]))
        self.assertFalse(eligible(ctx,rows[1:]))
        self.assertFalse(eligible(ctx,[["x",32769,1],rows[1]]))
        ctx.cudagraph_runtime_mode.name="FULL"
        self.assertFalse(eligible(ctx,rows))

    def test_wrong_parent(self):
        with self.assertRaises(ValueError):
            slots102.render(b"")

    def test_original_restored_on_model_failure(self):
        obj=object()
        mod=NS(recurrent_gated_delta_rule=obj)
        runner=NS(model=NS(model=NS(layers=[])))
        def fail():
            self.assertIsNot(mod.recurrent_gated_delta_rule,obj)
            raise RuntimeError("model error")
        with patch.dict("sys.modules",{"vllm_ascend.ops":NS(gdn=mod)}):
            with self.assertRaisesRegex(RuntimeError,"model error"):
                self.ns["_watch102"](None,runner,{},fail)
        self.assertIs(mod.recurrent_gated_delta_rule,obj)

    def test_private_and_single_write(self):
        save=self.ns["_save102"]
        buf=b"test state"
        t=NS(numpy=lambda:buf)
        item=dict(tensors={"post":(t,[len(buf)],[1],"torch.uint8")})
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            args=(root,1,580,4,None,sha256(buf).hexdigest(),item)
            pin=save(*args)
            body=root/"s580-l4"/"meta.json"
            self.assertEqual(sha256(body.read_bytes()).hexdigest(),pin)
            with self.assertRaises(FileExistsError):
                save(*args)
            self.assertEqual(sha256(body.read_bytes()).hexdigest(),pin)

    def test_active_width(self):
        fold=self.ns["_hashes102"]
        class Buf(bytes):
            def numpy(self):
                return memoryview(self)
            def __len__(self):
                return 2
        span=12*128*128*4
        a,b=b"\0"*span,b"\1"*span
        self.assertEqual(fold(Buf(a+b)),[sha256(z).hexdigest() for z in (a,b)])
        with self.assertRaises(ValueError):
            fold(Buf(a+b[:-1]))
