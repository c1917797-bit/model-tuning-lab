"""Synthetic CPU-only evidence for pool72. No model or service execution."""
import json
from pathlib import Path
import tempfile
import unittest

import pool72 as p


def files(folder, arm, blocks, n, override=None, before=924, per=47):
    root = folder / arm
    (root/"client").mkdir(parents=True)
    tokens = int(blocks / per * p.LIMIT)
    header = (f"NPU KV cache size: {tokens:,} tokens, Maximum concurrency for "
              f"33,280 tokens per request: {tokens/p.LIMIT:.2f}x")
    argv = ["serve", "--port", "11111"]
    err = ""
    if override is not None:
        argv += [p.OPTION, str(override)]
        err = f"Overriding num_gpu_blocks={before} with num_gpu_blocks_override={override}\n"
    (root/"server.stdout").write_text("\n".join((header, *p.CONFIG))+"\n")
    (root/"server.stderr").write_text(err)
    (root/"ENTRY_PLAN.json").write_text(json.dumps(dict(arm=arm, argv=argv)))
    with (root/"client/engine-metrics.jsonl").open("w") as out:
        for i in range(n):
            x = 1-i/(blocks-1)
            doc = dict(http_status=200, phase="during", received_ns=i+1, started_ns=i,
                       body='# TYPE vllm:kv_cache_usage_perc gauge\n'
                            'vllm:kv_cache_usage_perc{engine="0",model_name="test"} '
                            f'{x}\nother{{}} 42.0\n')
            out.write(json.dumps(doc)+"\n")
    return root


class TestPool(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        self.a = files(d/"a","Aobs",924,313)
        self.b = files(d/"b","Bobs",892,363)
        self.r = files(d/"r","Aobs",892,335,892)

    def test_multi_solution_and_unique_pair(self):
        a,b = p.read(self.a),p.read(self.b)
        self.assertEqual((a["tokens"],b["tokens"]),(654270,631611))
        self.assertEqual((a["denominator"],b["denominator"]),(923,891))
        self.assertEqual((a["samples"],b["samples"]),(313,363))
        self.assertEqual([(x["blocks"], x["per_request"]) for x in a["solutions"]],
                         [(924,47),(55381,2817)])
        self.assertEqual([(x["blocks"], x["per_request"]) for x in b["solutions"]],
                         [(892,47),(17821,939),(34750,1831),(51679,2723)])
        report = p.pair(a,b)
        self.assertTrue(report["assumed_common_per_request"])
        self.assertEqual((report["blocks_A"],report["blocks_B"],report["per_request"]),
                         (924,892,47))
        # A single group log and repeated identical logs carry the same claim.
        with (self.r/"server.stderr").open("a") as out:
            out.write("\n".join(p.CONFIG*3))
        checked = p.checked_control(p.read(self.r), json.loads(json.dumps(report)))
        self.assertEqual((checked["blocks_R"],checked["per_request"],checked["tokens_R"]),
                         (892,47,631611))
        self.assertTrue(checked["capacity_match"])
        self.assertFalse(checked["page_table_equality_proven"])
        self.assertFalse(checked["formal"])
        json.dumps(checked, allow_nan=False)

    def test_control_requires_actual_capacity(self):
        pair = p.pair(p.read(self.a),p.read(self.b))
        r = p.read(self.r)
        for changes in (dict(log_overrides=[]),dict(log_overrides=[[891,892]]),
                        dict(log_overrides=[[924,891]]),dict(log_overrides=[[924,892],[920,892]]),
                        dict(cli_override=None),dict(cli_override=893),dict(tokens=654270),
                        dict(role="Bobs"),dict(groups={}),dict(denominator=890)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                p.checked_control(dict(r,**changes),pair)
        with self.assertRaises(ValueError):
            p.checked_control(r,dict(pair,blocks_B=893))
        # The controller can request 892 yet receive the wrong pool.
        wrong = files(self.r.parent/"other","Aobs",924,123,892)
        with self.assertRaises(ValueError):
            p.checked_control(p.read(wrong),pair)

    def test_reference_constraints(self):
        a,b,r = [p.read(root) for root in (self.a,self.b,self.r)]
        for x,y in ((a,a),(b,a),(r,b),(a,dict(b,log_overrides=[[924,892]])),
                    (a,dict(a,role="Bobs")),(a,dict(b,groups={})),
                    (a,dict(b,solutions=b["solutions"][:1]))):
            with self.assertRaises(ValueError):
                p.pair(x,y)
        with self.assertRaises(ValueError):
            p.pair(a,p.read(files(self.r.parent/"other","Bobs",892,100,per=48)))

    def test_metric_gates(self):
        path = self.a/"client/engine-metrics.jsonl"
        rows = path.read_text().splitlines()
        sample = json.loads(rows[0])
        for doc in (dict(sample,http_status=500),{},dict(sample,body=None),dict(sample,body=""),
                    dict(sample,body=sample["body"]*2),
                    *(dict(sample,body=p.METRIC+"} "+value)
                      for value in ("nan","-0.1","1.1",str(1/79),"bad"))):
            path.write_text("\n".join([json.dumps(doc)]+rows[1:]))
            with self.assertRaises(ValueError):
                p.read(self.a)
        for short in (rows[:20],rows[:5]*20):
            path.write_text("\n".join(short))
            with self.assertRaises(ValueError):
                p.read(self.a)
        # A half-occupied sample still permits the larger A solution alone.
        path.write_text("\n".join([json.dumps(dict(sample,body=p.METRIC+"} 0.5"))]+rows[1:]))
        a = p.read(self.a)
        self.assertEqual(a["solutions"],[dict(blocks=55381, per_request=2817)])
        with self.assertRaises(ValueError):
            p.pair(a,p.read(self.b))

    def test_conflict_log_and_duplicate_cli(self):
        path = self.r/"server.stderr"
        original = path.read_text()
        for bad in (p.CONFIG[0].replace("128","256"), p.CONFIG[1].replace("896","128"),
                    p.CONFIG[2].replace("13.71","14.72"),"Overriding num_gpu_blocks=bad",
                    "NPU KV cache size: 631,611 tokens, Maximum concurrency for 66,048 tokens"):
            path.write_text(original+bad)
            with self.assertRaises(ValueError):
                p.read(self.r)
        path.write_text(original)
        plan = self.r/"ENTRY_PLAN.json"
        doc = json.loads(plan.read_text())
        for argv in ([p.OPTION,"892"]+doc["argv"], ["serve","--num_gpu_blocks_override=892"],
                     doc["argv"]+["--other"], ["serve",p.OPTION,"+892"]):
            plan.write_text(json.dumps(dict(doc,argv=argv)))
            with self.assertRaises(ValueError):
                p.read(self.r)


if __name__ == "__main__":
    unittest.main()
