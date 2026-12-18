"""Synthetic C16/1024 HTTP, worker and graph tests. No NPU or model files."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import audit_hypic_c16 as gate
import hypic_c16_client as client


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def command():
    return ["vllm", "serve", "model", "--host", "127.0.0.1", "--port", "51000",
            "--served-model-name", "qwen38-27b", "--tensor-parallel-size", "4", "--seed", "0",
            "--max-model-len", "34816", "--max-num-batched-tokens", "30000",
            "--max-num-seqs", "16", "--gpu-memory-utilization", "0.9", "--dtype", "bfloat16",
            "--mamba-cache-mode", "align", "--mamba-ssm-cache-dtype", "float32", "--block-size", "1536",
            "--kv-cache-dtype", "auto", "--enable-prefix-caching", "--enable-prompt-tokens-details",
            "--enable-chunked-prefill", "--async-scheduling", "--language-model-only",
            "--compilation-config", json.dumps(dict(mode=3, cudagraph_mode="FULL_DECODE_ONLY",
                                                     cudagraph_capture_sizes=gate.SIZES,
                                                     pass_config={"enable_sp": False}))]


def response(root, name, index, active):
    hot = index >= 2
    count, rid = (1024 if hot else 1), "cmpl-"+name
    # Two preheats, then rolling windows of 16, 16, 8. B is 25% faster.
    duration = 800_000 if active else 1_000_000
    start = (20_000_000 if active else 1_000_000) + duration * ((index-2)//16+2 if hot else index)
    ids = list(range(count))
    if active and name == "case01":
        ids[21] += 1
    request = client.canonical(dict(prompt=[index], model="qwen38-27b", temperature=0, seed=0,
                                    min_tokens=count, max_tokens=count, stream=True, ignore_eos=True,
                                    return_token_ids=True, stream_options={"include_usage": True}))
    (root/(name+".request")).write_bytes(request)
    usage = dict(prompt_tokens=1, completion_tokens=count, prompt_tokens_details=dict(cached_tokens=0) if hot else None)
    events = [dict(id=rid, choices=[dict(index=0, token_ids=ids[:1])])]
    if hot:
        events.append(dict(id=rid, choices=[dict(index=0, token_ids=ids[1:])]))
    events.extend([dict(id=rid, choices=[dict(index=0, finish_reason="length")]),
                   dict(id=rid, choices=[], usage=usage)])
    wire, times = b"", []
    for i, event in enumerate(events):
        times.append([len(wire), start + duration//10*(i+1)])
        wire += b"data: "+client.canonical(event)+b"\n\n"
    times.append([len(wire), start+duration])
    wire += b"data: [DONE]\n\n"
    (root/(name+".sse")).write_bytes(wire)
    save(root/(name+".events.json"), times)
    r = dict(request_sha256=gate.sha(request), sse_sha256=gate.sha(wire), status=200, response_id=rid,
             submit_ns=start, first_ns=times[0][1], last_ns=times[int(hot)][1], done_ns=times[-1][1],
             finish_reason="length", usage=usage, output_token_ids=ids)
    save(root/(name+".json"), r)
    return r


class C16(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        self.a, self.b = home/"native", home/"candidate"
        self.wheel = home/"hypic.whl"
        with ZipFile(self.wheel, "w") as archive:
            archive.writestr("hypic_ascend/core/gdn.py", "# stub")
            archive.writestr("hypic_ascend-1.dist-info/entry_points.txt",
                             "[vllm.general_plugins]\nhypic_ascend = hypic_ascend.plugin:register\n")
        source, wheel = gate.wheel_hashes(self.wheel)
        self.inputs = {k:[i] for i,k in enumerate(["prefix", "warm"] + gate.KEYS)}
        for name, folder in (("A", self.a), ("B", self.b)):
            active = name == "B"
            folder.mkdir()
            (folder/"exit_code").write_text("0")
            save(folder/"pid.json", dict(pid=5, start_ticks=10))
            save(folder/"cleanup.json", dict(pid=5, server_exit=0))
            save(folder/"launch.json", dict(command=command(), arm=name, mode="v2p2" if active else "native",
                 plugins=gate.STOCK+(",hypic_ascend" if active else ""), source_sha256=source if active else None,
                 wheel_sha256=wheel if active else None, env_sha256="b"*64, launcher_sha256="c"*64, verify=False,
                 client_sha256="d"*64, manifest_sha256=gate.FIXTURE, origin_plan_sha256=gate.PLAN,
                 tasks=[["prefix", 3073, 1], ["warm", 16384, 1]] + [[k, 32768, 1024] for k in gate.KEYS]))
            (folder/"server.stdout").write_text("Asynchronous scheduling is enabled\nFULL_DECODE_ONLY\n")
            (folder/"server.stderr").touch()
            rows = [response(folder,k,i,active) for i,k in enumerate(self.inputs)]
            save(folder/"client_metrics.json", client.metrics(rows[2:]))
        self.workers = self.b/"workers"
        self.workers.mkdir()
        layers = dict(fa_layers=list(range(3,64,4)), gdn_layers=[i for i in range(64) if i%4 != 3])
        for rank in range(4):
            w = dict(rank=rank, physical_npu=rank+2, serving_pid=10+rank, source_sha256=source)
            save(self.workers/f"worker-{rank}.json", dict(**w, **layers, mode="v2p2", adapter="0.30.0",
                 mtp=False, model_config_sha256=gate.MODEL, upstream=gate.UPSTREAM,
                 native_decode_graphs=True, native_graph_sha256=gate.GRAPH))
            save(self.workers/f"warm-{rank}.jsonl", dict(**w, segment_sha256=gate.DOC, admitted=True,
                 gdn_layers=48, fa_layers=16, request_id=gate.sha(b"cmpl-warm-0"), capsule_bytes=1024,
                 cache_bytes=1024, cache_max_bytes=2048))
            with (self.workers/f"hit-{rank}.jsonl").open("w") as out:
                for k in reversed(gate.KEYS):
                    print(json.dumps(dict(**w, **layers, request_id=gate.sha(("cmpl-"+k+"-0").encode()),
                          segment_sha256=gate.DOC, segment_start=gate.START[k], segment_length=16384,
                          skipped_rows=16376, native_prefix_tokens=0, prefill_start_tokens=0, stage_end=30000,
                          input_batch_native_decodes=3, input_batch_requests=4, readback_enabled=False,
                          batch_compaction=True)), file=out)
            save(self.workers/f"graph-replays-{rank}.jsonl", dict(**w, actual_rows=3, padded_rows=4,
                 event="native_aclgraph_replay", request_role="hypic", runtime_mode="FULL",
                 native_graph_sha256=gate.GRAPH, graph_id=500, entry_output_ptr=16, returned_output_ptr=16,
                 request_ids=["cmpl-"+k+"-0" for k in gate.KEYS[:3]]))

    def verify(self):
        with patch.object(gate, "fixture", return_value=self.inputs):
            return gate.audit(self.a, None, self.b, self.wheel)

    def test_native_audit(self):
        with patch.object(gate, "fixture", return_value=self.inputs):
            report = gate.audit(self.a, None)
        self.assertNotIn("plugin", report)
        self.assertEqual(report["native"]["metrics"]["output_tokens"], 40960)

    def test_rank_without_hit_receipts(self):
        (self.workers/"hit-1.jsonl").unlink()
        report = self.verify()
        self.assertEqual(report["coverage"]["unconfirmed_graphs"], [0, 1, 0, 0])
        self.assertIn("graph_verified", report["failed_checks"])
        self.assertIn("mean_e2e_s", report["plugin"]["metrics"])

    def test_metrics_and_divergence(self):
        audit = self.verify()
        self.assertEqual(audit["output_matches"], 39)
        self.assertEqual(audit["first_difference"], 22)
        self.assertFalse(audit["formal_accepted"])
        self.assertIn("full_token_match", audit["failed_checks"])
        self.assertAlmostEqual(audit["change_pct"]["output_tokens_per_second"], 25)
        self.assertTrue(audit["coverage"]["graph_verified"])
        self.assertEqual(audit["coverage"]["skipped_logical_rows"], 40*16376)

    def test_missing_hit_is_reported(self):
        f = self.workers/"hit-1.jsonl"
        f.write_text("\n".join(f.read_text().splitlines()[1:]))
        audit = self.verify()
        self.assertEqual(audit["coverage"]["missing"], ["case40"])
        self.assertFalse(audit["coverage"]["full_hit_coverage"])
        self.assertIn("mean_ttft_ms", audit["plugin"]["metrics"])

    def test_unbound_graph(self):
        f = self.workers/"graph-replays-1.jsonl"
        save(f, dict(gate.read(f), returned_output_ptr=15))
        with self.assertRaisesRegex(ValueError, "unbound graph"):
            self.verify()

    def test_token_timing(self):
        f = self.a/"case01.events.json"
        stamps = gate.read(f)
        stamps[0][1] += 1
        save(f, stamps)
        with self.assertRaisesRegex(ValueError, "token timing"):
            self.verify()

    def test_wrong_concurrency(self):
        rows = {k:dict(gate.read(self.a/(k+".json")), probe=k) for k in self.inputs}
        rows["case17"]["submit_ns"] -= 1
        with self.assertRaisesRegex(ValueError, "HTTP concurrency"):
            gate.traffic(rows)

    def test_mtp_and_graph(self):
        with self.assertRaisesRegex(ValueError, "MTP"):
            gate.command(command()+["--speculative-config", "{}"])
        with self.assertRaisesRegex(ValueError, "graph mode"):
            gate.command(command()[:-1]+['{"pass_config":{"enable_sp":false},"cudagraph_mode":"NONE"}'])


if __name__ == "__main__":
    unittest.main()
