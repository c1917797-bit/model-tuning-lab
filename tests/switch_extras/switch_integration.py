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
    from switch_admit import checkpoint
    from switch_trial import digest, rank, replay, script_id
    from switch_release import verify, sha
    from switch_online import schedule, update
    from switch_record import write_new, build
    from switch_planner import transfer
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

    def test_retained_negative_and_no_duplicate_learning(self):
        record = {"artifacts":["sha256:"+"f"*64], "decision":"rejected"}
        write_new(record,"exp-20261229-first",self.root)
        with self.assertRaisesRegex(ValueError, "already registered"):
            write_new(record,"exp-20261229-duplicate",self.root)

    def test_target_regression_overrides_optimistic_prior(self):
        case = dict(self.case, mode="engine",source_tokenizer="a"*64,target_tokenizer="b"*64)
        frozen = loop.plan(case)
        workers = {str(i):[101+i] for i in range(2,6)}
        def report(side, start):
            return dict(complete=True,workers=workers,after=workers,arms=[],physical=[2,3,4,5],
                start_ns=start,end_ns=start+1,model=frozen[side],plan_sha256=digest(frozen),
                side=side,options=engine.ARM,load_seconds=1,
                versions=dict(vllm="0.30.0",vllm_ascend="0.30.0",torch="2",torch_npu="2"))
        def arm(width,gain):
            c = dict(seconds=1.,tokens=16,ids="a"*64,prompt_ids="b"*64,correct=8)
            t = dict(c,seconds=1/(1+gain))
            samples = [{"1":c,str(width):t},{str(width):t,"1":c}]*2
            return dict(warmup=[c,t],width=width,accepted=True,samples=samples)
        src,dst = report("source",1),report("target",3)
        src["arms"] = [arm(w,1.) for w in engine.BATCHES]
        for i in range(2):
            w = engine.select(src,dst["arms"])
            a = arm(w,-.2)
            a["migration"] = transfer([([1],1.)],[1],[-.2],.1,0)
            dst["arms"].append(a)
        pair = dict(source=src,target=dst)
        result = loop.observe(case, frozen, pair)
        paths = []
        for side, data in pair.items():
            path = self.root/(side+"-run.json")
            paths.append(path)
            path.write_text(json.dumps(data))
            proof = dict(receipt_sha256=sha(path.read_bytes()), exit_code="0",
                         native_exit=dict(status=0), native_id="mst-"+side+".abc",
                         scheduler_id="tp4-mst-"+side+".xyz",
                         started_target_clock="1970-01-01T00:00:00Z",
                         ended_target_clock="1970-01-01T00:00:01Z")
            proof.update({"npu-before.txt":True,"npu-after.txt":True})
            path.with_name(path.stem+"-proof.json").write_text(json.dumps(proof))
        record = build(case, frozen, paths)
        self.assertEqual(record["decision"], "rejected")
        self.assertEqual(record["protocol"]["budget"],2)
        self.assertEqual(record["results"]["batch_choices"], [a["width"] for a in dst["arms"]])
        write_new(record,"exp-20261229-engine",self.root)
        for row in result["feedback"]:
            self.assertEqual(row["route"],"review")
            self.assertEqual(row["calibration"]["route"],"review")
        dst["arms"].pop()
        dst["complete"] = False
        with self.assertRaisesRegex(ValueError,"truncated"):
            loop.observe(case, frozen, pair)

    def test_self_transfer_is_not_new_evidence(self):
        case = dict(self.case, mode="engine",source_tokenizer="a"*64,target_tokenizer="a"*64)
        case["target_index"] = case["source_index"]
        case["target_path"] = case["source_path"]
        case["catalog"]["target_sha256"] = case["catalog"]["source_sha256"]
        with self.assertRaisesRegex(ValueError,"identical checkpoint"):
            loop.plan(case)

    def test_pair_payload_pins_are_all_or_nothing(self):
        case = dict(self.case, source_shards_sha256=digest("old"))
        with self.assertRaisesRegex(ValueError,"pin both"):
            loop.plan(case)
        case["target_shards_sha256"] = digest("new")
        planned = loop.plan(case)
        for side in ("source","target"):
            self.assertEqual(planned[side]["shards_sha256"], case[side+"_shards_sha256"])

    def test_cpu_preflight_rejects_truncation_and_metadata_drift(self):
        tensor = json.dumps({"w":{"data_offsets":[0,8],"dtype":"F32","shape":[2]}}).encode()
        shard = self.root/"w.safetensors"
        shard.write_bytes(len(tensor).to_bytes(8,"little")+tensor+b"12345678")
        expected = {}
        for name, key, data in [("config.json","config",{}), ("tokenizer.json","tokenizer",{}),
                                ("model.safetensors.index.json","index",
                                 {"weight_map":{"w":shard.name}})]:
            path = self.root/name
            path.write_bytes(json.dumps(data).encode())
            expected[key+"_sha256"] = sha(path.read_bytes())
        self.assertEqual(checkpoint(self.root,expected), {"tensors":1,"shards":1})
        with self.assertRaisesRegex(ValueError,"drift"):
            checkpoint(self.root,dict(expected,tokenizer_sha256="b"*64))
        shard.write_bytes(shard.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError,"offsets"):
            checkpoint(self.root,expected)

    def test_operator_uses_real_maintainer_scoring_before_admission(self):
        campaign = self.root/"campaign.json"
        op = dict(implementation="rewrite-attention", name="example", campaign=str(campaign),
                  scoring_revision="3ed2864")
        case = dict(self.case, mode="operator", operator=op)
        case["catalog"]["options"]["rewrite-attention"]["cost"] = 0
        for target, step in [(30,"review_build_and_oracle"), (60,"baseline_measurement_required"),
                            (105,"blocked")]:
            campaign.write_text(json.dumps(dict(operator="example",cases=[
                dict(case_id="tail",baseline_us=100,target_us=target)])))
            op["sha256"] = {"campaign":sha(campaign.read_bytes())}
            result = loop.plan(case)
            self.assertEqual(result["operator"]["next_action"],step)
            self.assertFalse(result["operator"]["device_requested"])
            self.assertFalse(result["operator"]["generation_started"])
            self.assertFalse(result["deployment_permitted"])
        campaign.write_text("{}")
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            loop.plan(case)
        with self.assertRaisesRegex(ValueError, "independent validation"):
            loop.plan(self.case)
