"""Cross-stage invariants, synthetic unit inputs only."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"scripts"))
try:
    import switch_engine as engine
    import switch_loop as loop
    from switch_arch import inspect_config
    from switch_trial import digest, rank, replay, script_id
    from switch_release import verify, sha
    from switch_online import schedule, update
finally:
    sys.path.pop(0)


class Loop(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        cfg = dict(model_type="qwen3_5", text_config=dict(
            model_type="qwen3_5_text", num_attention_heads=24, num_key_value_heads=4,
            hidden_size=5120, num_hidden_layers=4, head_dim=256,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
            linear_num_key_heads=16, linear_num_value_heads=48, linear_conv_kernel_dim=4,
            linear_key_head_dim=128, linear_value_head_dim=128, mtp_num_hidden_layers=1),
            vision_config={})
        self.case = loop.load(ROOT/"configs/switch_cch910.json")
        for side in ["source", "target"]:
            path = self.root/(side+".json")
            path.write_text(json.dumps(dict(cfg, version=side)))
            self.case[side+"_path"] = str(path)
            self.case["catalog"][side+"_sha256"] = inspect_config(path)["sha256"]
        self.p = loop.plan(self.case)

    def simulate(self):
        def record(side, rows, begin):
            order = [64]+rows
            return dict(schema="switch-projection/v2", knob="barriers",
                        run_id=str(begin), plan_sha256=digest(self.p),
                        source_sha256=script_id("switch_projection.py"),
                        **self.p[side], weight_sha256={"k_proj":side[0]*64, "v_proj":"a"*64},
                        weight_shape=[2048,5120], start_ns=begin, end_ns=begin+1,
                        environment=dict(physical=2, logical=0, visible_count=1,
                                         ASCEND_RT_VISIBLE_DEVICES="0", pid=42,
                                         npu_smi=dict(card=2, soc="910B4", pid=42)),
                        seed=1739,warmup=3,repeats=8,orders=[order,order[::-1]]*4,
                        results={str(r):dict(timing_ms=[r+5]*8, median_ms=r+5,
                                 projected_rows_per_second=4096000/(r+5),
                                 correctness=True,max_abs=0) for r in order})
        receipt = dict(plan_sha256=digest(self.p),
                       source=record("source",self.p["rows"],1), targets=[])
        receipt["decision"] = replay(self.p,receipt,
            lambda rows, pin: record("target",rows,3+len(receipt["targets"])*2))
        return receipt

    def test_paired_controller_and_rejection(self):
        receipt = self.simulate()
        report = loop.observe(self.case,self.p,receipt)
        self.assertEqual(len(report["feedback"]),2)
        self.assertFalse(report["deployment_permitted"])
        self.assertEqual(len(report["remaining"]),4)
        for key in ["index_sha256","plan_sha256","source_sha256"]:
            bad = deepcopy(receipt)
            bad["targets"][0][key] = "f"*64
            with self.assertRaises(ValueError):
                loop.observe(self.case,self.p,bad)
        receipt["targets"][1]["environment"]["pid"] += 1
        with self.assertRaises(ValueError):
            loop.observe(self.case,self.p,receipt)

    def test_no_transfer_on_source_mismatch(self):
        source = self.simulate()["source"]
        for r in self.p["rows"]:
            source["results"][str(r)]["correctness"] = False
        self.assertEqual(rank(source, self.p["rows"], {}), [])

    def test_native_digest_and_ownership(self):
        f = self.root/"report"
        f.write_text(json.dumps(dict(physical=[2,3,4,5], start_ns=100, end_ns=300)))
        d = dict(receipt_sha256=sha(f.read_bytes()), exit_code="0", native_exit=dict(status=0),
                 native_id="mst-demo.abc", scheduler_id="tp4-mst-demo.xyz",
                 started_target_clock="1970-01-01T00:00:00Z", ended_target_clock="1970-01-01T00:00:01Z")
        d.update({"npu-before.txt":True,"npu-after.txt":True})
        verify(d,f,[2,3,4,5])
        d["npu-after.txt"] = False
        with self.assertRaises(ValueError):
            verify(d,f,[2,3,4,5])
        d["npu-after.txt"] = True
        f.write_text("{}")
        with self.assertRaises(ValueError):
            verify(d,f,[2,3,4,5])

    def test_service_feedback_and_scope(self):
        case = self.case
        case["mode"] = "service"
        case["service"] = dict(base_url="http://127.0.0.1:8000", model="example",
                runtime_sha256="b"*64, active_implementations=self.p["cover"]["selected"],
                candidates=[32,48,80,96],control=64)
        for i in range(2):
            frozen = loop.plan(case)
            with patch("switch_online.service_result",return_value=dict(
                    evidence=str(i)*64, gain=.1, status="accepted",margins=[.1,.1,.08,0])):
                case=update(case,frozen,{})
        self.assertEqual(len(loop.plan(case)["ranking"]),2)
        case["service"]["runtime_sha256"]="c"*64
        with self.assertRaisesRegex(ValueError,"incompatible history"):
            schedule(case,self.p["cover"])

    def test_engine_strict_pair(self):
        sample = dict(ids="a"*64, prompt_ids="b"*64,correct=8,tokens=16,seconds=.1)
        arm = dict(width=2,warmup=[sample,sample],
                   samples=[{"1":sample,"2":sample},{"2":sample,"1":sample}]*2)
        self.assertTrue(engine.accepted(arm))
        arm["warmup"] = [sample,dict(sample,ids="c"*64)]
        self.assertFalse(engine.accepted(arm))
