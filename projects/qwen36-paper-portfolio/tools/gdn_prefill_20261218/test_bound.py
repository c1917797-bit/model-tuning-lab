"""Stand-in dispatcher for the real 0.30 copied-method regression. CPU only."""
from types import SimpleNamespace
import unittest

import gdn_split_bound as candidate


def schedule(*counts):
    return SimpleNamespace(num_scheduled_tokens=dict(enumerate(counts)),
                           scheduled_spec_decode_tokens={i:[1] for i,n in enumerate(counts) if n==2})


class TestBinding(unittest.TestCase):
    def setUp(self):
        class Donor:
            def forward(self):
                raise AssertionError("outer forward should not change")

            def _forward_core(layer, *args, **kwargs):
                self.calls.append(layer.prefix)

        class Receiver:
            _forward_core = Donor._forward_core
            forward = Donor.forward

        self.donor, self.receiver = Donor, Receiver
        self.table = {}
        self.meta = {}
        for i in candidate.LAYERS:
            layer = Receiver()
            layer.prefix = f"model.layers.{i}.linear_attn"
            self.table[layer.prefix] = layer
            self.meta[layer.prefix] = SimpleNamespace(_gdn_split_plan=(2,9,(0,2)))
        self.events = []
        self.calls = []
        self.arrivals = []
        self.layers = list(self.table.values())
        self.run = SimpleNamespace(execute_model=self.execute)

    def install(self):
        original = self.donor._forward_core

        def hook(layer, *args, **kwargs):
            self.arrivals.append(layer.prefix)
            return original(layer, *args, **kwargs)

        self.donor._forward_core = hook

    def execute(self, scheduler_output):
        for layer in self.layers:
            layer._forward_core(mixed_qkv=1,b=2,a=3,core_attn_out=4)
        return "returned"

    def bind(self):
        candidate.bind(self.run, self.table, self.donor, self.receiver, lambda:
                       SimpleNamespace(no_compile_layers=self.table, attn_metadata=self.meta),
                       self.install, lambda event,**kwargs:self.events.append(dict(event=event,**kwargs)))

    def test_old_donor_miss(self):
        self.install()
        self.run.execute_model(schedule(2,9))
        self.assertEqual(len(self.calls),48)
        self.assertFalse(self.arrivals)

    def test_binding_once_per_layer(self):
        self.bind()
        self.run.execute_model(schedule(11))
        self.run.execute_model(schedule(2,2))
        self.assertEqual(self.run.execute_model(schedule(2,9)), "returned")
        self.assertEqual(self.calls, self.arrivals)
        self.assertEqual(len(self.calls),144)
        self.assertEqual(self.events[-1]["layers"], list(candidate.LAYERS))
        self.assertEqual(self.events[-1]["shape"], [2,9,"contiguous"])
        self.assertEqual([x["event"] for x in self.events], ["bound", "prefill", "mixed"])

    def test_duplicate_rejected_before_second_write(self):
        self.bind()
        self.layers.insert(0,self.layers[0])
        with self.assertRaisesRegex(RuntimeError, "repeated"):
            self.run.execute_model(schedule(2,9))
        self.assertEqual(len(self.calls),1)
        self.assertEqual(self.events[-1]["event"],"failure")

    def test_empty_step_rejected_immediately(self):
        self.bind()
        self.layers.clear()
        with self.assertRaisesRegex(RuntimeError,"missing live"):
            self.run.execute_model(schedule(11))

    def test_missing_metadata(self):
        self.bind()
        self.meta[self.layers[0].prefix]._gdn_split_plan = None
        with self.assertRaisesRegex(RuntimeError,"metadata builder"):
            self.run.execute_model(schedule(2,9))
        self.assertFalse(self.calls)

    def test_override(self):
        self.layers[0]._forward_core = self.layers[0]._forward_core
        with self.assertRaisesRegex(RuntimeError,"override"):
            self.bind()

    def test_missing_static_layer(self):
        self.table.pop(self.layers[-1].prefix)
        with self.assertRaisesRegex(RuntimeError,"all 48"):
            self.bind()


class TestAudit(unittest.TestCase):
    def setUp(self):
        import json
        from pathlib import Path
        import tempfile
        import audit_bound as audit
        self.audit = audit
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        arm = Path(tmp.name)
        root = self.root = arm/audit.KEY
        root.mkdir()
        (arm/"site").mkdir()
        hashes = {}
        for name in ("gdn_split_bound.py","gdn_split_probe.py"):
            (arm/"site"/name).write_bytes((audit.HERE/name).read_bytes())
            hashes[name] = audit.digest(arm/"site"/name)
        (arm/"ENTRY_PLAN.json").write_text(json.dumps(dict(
            arm="B", formal_comparison=False, plugin_hashes=hashes,
            plugin_env=dict(VLLM_PLUGINS="ascend,gdn_split_bound",GDN_SPLIT_OUT=str(root),
                            GDN_SPLIT_MODE="verify",GDN_SPLIT_EVERY="1"))))
        for rank in range(4):
            init = dict(event="init", rank=rank, mode="verify", every=1, pid=40+rank,
                        sha=audit.old.PLUGIN, native=audit.old.NATIVE)
            mixed = dict(event="mixed",rank=rank,step=1,scheduled=8064,requests=3,spec=2)
            move = dict(mixed,contiguous=48,interleaved=0,fallback=0,merge_fallback=0,
                        row_splits=288,views=192,direct_merges=48,checked=48,checked_splits=288,
                        returned=True)
            self.log(root/f"gdn-split-{rank}.jsonl",[init,move])
            rows = [dict(init, native=audit.PINS,sha=audit.BOUND),
                    dict(event="bound",rank=rank,layers=audit.LAYERS,receiver="QwenGatedDeltaNetAttention"),
                    dict(event="prefill",rank=rank,layers=audit.LAYERS,requests=1,scheduled=8064,
                         spec=0,step=0),
                    dict(mixed,layers=audit.LAYERS,shape=[4,8060,"contiguous"])]
            self.log(root/f"binding-{rank}.jsonl",rows)
        self.last = rows

    def log(self, path, rows):
        import json
        path.write_text("".join(json.dumps(x)+"\n" for x in rows))

    def test_receipt_pair(self):
        result = self.audit.audit(self.root,expected_steps=1)
        self.assertEqual(result["per_rank"]["checked_splits"],288)
        self.assertTrue(result["full_recorded_transform_check"])
        self.assertTrue(result["plan_sha256"])
        with self.assertRaises(ValueError):
            self.audit.audit(self.root,expected_steps=2)

    def test_invalid_alias_or_shape(self):
        for position, field, value in [(0,"pid",80), (0,"sha","wrong"),
                                       (1,"receiver","Donor"), (2,"layers",[0]*48),
                                       (3,"layers",self.audit.LAYERS[1:]),
                                       (3,"shape",[4,8061,"contiguous"]),
                                       (3,"shape",[4,8060,"interleaved"]),
                                       (3,"event","failure"), (3,"step",2)]:
            with self.subTest(field=field):
                rows = [x.copy() for x in self.last]
                rows[position][field] = value
                self.log(self.root/"binding-3.jsonl",rows)
                with self.assertRaises(ValueError):
                    self.audit.audit(self.root)

    def test_staged_bytes(self):
        (self.root.parent/"site"/"gdn_split_bound.py").write_bytes(b"drift")
        with self.assertRaises(ValueError):
            self.audit.audit(self.root)


if __name__ == "__main__":
    unittest.main()
