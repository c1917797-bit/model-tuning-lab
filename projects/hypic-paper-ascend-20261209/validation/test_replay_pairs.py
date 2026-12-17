"""Synthetic six-arm campaign. No device, runtime or model dependencies."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import audit_replay_pairs as audit


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


class Reader:
    """Replace only the unavailable pinned SSE parser and frozen prompt data."""
    @staticmethod
    def exact_request(client, key, prompt, model, summary):
        return audit.gate.read(client/key/"receipt.json")

    @staticmethod
    def peak_inflight(measured):
        return len(measured)


def argv():
    return ["vllm", "serve", "model", "--host", "127.0.0.1", "--port", "51000",
            "--served-model-name", "qwen38-27b", "--tensor-parallel-size", "4", "--seed", "0",
            "--max-model-len", "33280", "--max-num-batched-tokens", "8064",
            "--max-num-seqs", "32", "--gpu-memory-utilization", "0.94", "--dtype", "bfloat16",
            "--mamba-cache-mode", "align", "--mamba-ssm-cache-dtype", "float32",
            "--kv-cache-dtype", "auto", "--enable-prefix-caching", "--enable-prompt-tokens-details",
            "--enforce-eager", "--enable-chunked-prefill", "--no-async-scheduling",
            "--language-model-only", "--speculative-config",
            '{"method":"qwen3_5_mtp","num_speculative_tokens":1}']


class Campaign(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.path = self.root/"manifest.json"
        self.prompts = dict.fromkeys(audit.gate.KEYS)
        self.manifest = dict(protocol="same-schedule-v1", order=list(audit.ORDER),
                             arms={}, launcher_sha256="b"*64, plugin_sha256="a"*64, qualifications=[])
        proof = dict(same_order=True, same_layout=True, same_targets=True)
        checks = dict(steps_per_rank=181, ranks={r: dict(exact_checks=8688, replays=8688)
                                              for r in "0123"})
        match = dict(full_token_match=True, stream_matches=34, first_difference=None, mismatches=[])
        for i, record in enumerate([dict(probe=dict(**checks, trace=proof)), dict(pair=proof, workers=checks)]):
            path = self.root/f"qual{i}.json"
            write(path, dict(**record, comparison=match))
            self.manifest["qualifications"].append(dict(path=str(path), sha256=audit.gate.sha(path.read_bytes())))
        for mocked in (patch.object(audit, "QUALIFICATIONS",
                                    [v["sha256"] for v in self.manifest["qualifications"]]),
                       patch.object(audit.gate, "load_reader", return_value=Reader),
                       patch.object(audit.gate, "freeze", return_value=self.prompts)):
            mocked.start()
            self.addCleanup(mocked.stop)

    def arm(self, label, start, wall):
        native = label.startswith("A")
        stage = self.root/label
        self.manifest["arms"][label] = str(stage)
        d = stage/("native" if native else "candidate")
        client = d/"client"
        client.mkdir(parents=True)
        (stage/"exit_code").write_text("0")
        write(d/"ENTRY_PLAN.json", dict(arm=label, candidate_installed=not native,
              plugin_sha256=None if native else "a"*64, launcher_sha256="b"*64,
              formal_comparison=True, simultaneous=True, primed_rows=0, ordered=False,
              profiling=False, verify=False, sampler_trace=False, argv=argv()))
        write(d/"RUNTIME_IDENTITY.json", {"framework": "0.30"})
        write(d/"CLEANUP.json", dict(members_after=[], server_exit_code=0))
        write(d/"PREFIX_REUSE.json", dict(observed_reuse_tokens=16128, verified_positive_reuse=True,
              cache_alignment=dict(conservative_shared_prefix_floor=16128, group_sizes=[[896]*4],
                                   logged_scheduler_lcm=[896], server_log_receipts=["ok"])))
        write(client/"NATIVE_ITERATION_GEOMETRY.json", dict(complete_streams=34,
              peak_actual_generation_width=32, pure_stock_MTP1_BS32_64_ticks=6, observed_bs32_iterations=6))
        write(client/"CLIENT_RESULT.json", dict(warmups=[{}]*2, measured=[{}]*32))
        ttft = 1000 if native else 1100
        tpot = (wall*1000 - ttft)/511
        for i, key in enumerate(audit.gate.KEYS):
            req = client/key
            req.mkdir()
            submit = (start + min(i, 2)) * 10**9
            sse = f"{label}_{key}".encode()
            (req/"response.sse").write_bytes(sse)
            ids = [42]*512
            if key == "request-14" and not native:
                ids[21] = 77
            write(req/"receipt.json", dict(key=key, response_id=label+key,
                  request_sha256=audit.gate.sha(key.encode()), sse_sha256=audit.gate.sha(sse),
                  error=None, http_status=200, finish_reasons=["length"], output_token_ids=ids,
                  usage=[dict(prompt_tokens=32768, completion_tokens=512,
                              prompt_tokens_details=dict(cached_tokens=32256 if i == 1 else 16128))],
                  submit_ns=submit, done_ns=submit+(wall if i > 1 else 1)*10**9,
                  ttft_ns=ttft*10**6, tpot_ns=tpot*10**6))
        write(d/"NATIVE_RAW_ARM_RESULT.json", dict(complete=True, candidate_activated=not native,
              metrics=dict(output_tokens_per_second=16384/wall, mean_ttft_ms=ttft, mean_tpot_ms=tpot)))
        frames = [(1, 8064, 0, 0)] + [(0, 0, 32, 64)]*6 + [(0, 0, 10, 20)]
        (d/"server.stdout").write_text("".join(
            f"Iteration({i}): {a} context requests, {b} context tokens, {c} generation requests, "
            f"{e} generation tokens, iteration elapsed time: {wall*125} ms\n"
            for i, (a, b, c, e) in enumerate(frames)))
        if not native:
            (d/"workers").mkdir()
            for rank in range(4):
                path = d/"workers"/f"graph-{rank}.jsonl"
                path.write_text("".join(
                    json.dumps(dict(rank=rank, pid=100+rank, step=i, layers=n, checked=0,
                                    graphs=n, plugin_sha256="a"*64))+"\n"
                    for i, n in enumerate([0]*4+[48]*2, 1)))
        return d

    def audit(self):
        write(self.path, self.manifest)
        return audit.audit(self.path, self.root, self.root)

    def test_six_arms_and_order(self):
        for i, (label, wall) in enumerate(zip(audit.ORDER, (115, 100, 100, 90, 125, 100))):
            self.arm(label, 200*i, wall)
        result = self.audit()
        self.assertTrue(result["valid_campaign"] and result["same_schedule_passed"])
        self.assertEqual(result["burst_id_variation"]["pairs"]["A1:B1"]["first_difference"]["position"], 22)
        self.assertFalse(result["burst_id_variation"]["used_for_admission"])
        self.assertEqual(result["arms"]["A3"]["budget"]["stages"]["K1_full"]["steps"], 6)
        self.assertEqual(result["arms"]["B1"]["workers"]["2"]["replays"], 96)
        self.assertEqual([r["improvement_pct"][audit.THROUGHPUT] for r in result["pairs"]], [15, -10, 25])
        self.assertEqual(result["median"]["improvement_pct"][audit.THROUGHPUT], 15)
        self.assertEqual(result["mean"]["improvement_pct"][audit.THROUGHPUT], 10)
        self.assertEqual(result["mean"]["improvement_pct"]["mean_ttft_ms"], -10)
        self.assertGreater(result["median"]["improvement_pct"]["mean_tpot_ms"], 0)
        self.assertLess(result["pairs"][1]["improvement_pct"]["mean_e2e_s"], 0)
        self.assertTrue(result["median_throughput_ge_15pct"])
        self.assertFalse(result["median_throughput_gt_15pct"])
        write(self.root/"B3"/"candidate"/"RUNTIME_IDENTITY.json", {"framework": "other"})
        with self.assertRaisesRegex(ValueError, "runtime"):
            self.audit()
        self.manifest["arms"].pop("A3")
        with self.assertRaisesRegex(ValueError, "six"):
            self.audit()

    def test_single_arm_rejections(self):
        d = self.arm("B1", 0, 110)

        def one():
            return audit.audit_one(self.root/"B1", "B1", self.manifest, self.prompts, Reader)

        self.assertEqual(one()["pure_bs32_ticks"], 6)
        plan = d/"ENTRY_PLAN.json"
        original = audit.gate.read(plan)
        for key, value in [("ordered", True), ("verify", True), ("primed_rows", 256),
                           ("plugin_sha256", "9"*64), ("sampler_trace", True), ("profiling", True)]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                write(plan, dict(original, **{key: value}))
                one()
        write(plan, original)
        path = d/"workers"/"graph-3.jsonl"
        lines = path.read_text().splitlines()
        for key, value in [("step", 5), ("checked", 1), ("layers", 47), ("graphs", 0),
                           ("pid", 100), ("rank", 2), ("plugin_sha256", "9"*64)]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                path.write_text("\n".join(lines[:-1]+[json.dumps(dict(json.loads(lines[-1]), **{key: value}))]))
                one()
        path.write_text("\n".join(lines[:-1]))
        with self.assertRaisesRegex(ValueError, "missing or extra"):
            one()
        path.write_text("\n".join(lines))
        (self.root/"qual0.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "qualification bytes"):
            one()


if __name__ == "__main__":
    unittest.main()
