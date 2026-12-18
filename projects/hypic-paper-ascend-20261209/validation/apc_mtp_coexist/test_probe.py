"""CPU-only tests for the Q32 projection qualification. No vLLM imports."""
from contextlib import ExitStack
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from torch import nn
import torch

import audit
import q38_apc_mtp as probe


class Norm(nn.Module):
    def forward(self, x):
        return x * 2


class Column(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.weight = torch.tensor([value], dtype=torch.bfloat16)
        self.bias, self.gather_output = None, False

    def forward(self, x):
        return x * self.weight, None


def req(rid, prompt, **changes):
    fields = dict(req_id=rid, prompt_token_ids=prompt, num_computed_tokens=probe.APC)
    fields.update(changes)
    return NS(**fields)


def rt(prompt):
    batch = NS(req_id_to_index={"new": 1, "dec": 0}, req_ids=["dec", "new"],
               num_computed_tokens_cpu=[32769, probe.APC], req_prompt_embeds={})
    schedule = NS(scheduled_new_reqs=[req("new", prompt)], num_scheduled_tokens={"dec": 2, "new": 512},
                  scheduled_spec_decode_tokens={"dec": [7]}, scheduled_encoder_inputs={})
    return batch, schedule


class Reuse(unittest.TestCase):
    def setUp(self):
        self.modules = dict(zip(probe.MODULES, [Norm(), Column(3), Column(4)]))
        self.prompt = list(range(32768))
        self.tail = tuple(self.prompt[probe.APC:probe.END])
        self.allowed = {probe.digest(self.prompt)}
        self.rows = torch.arange(514*4).view(514, 4).remainder(23).to(torch.bfloat16)
        self.cache = {}
        self.gemm = patch.object(torch.ops.vllm, "unquantized_gemm",
                                 side_effect=lambda x, w, bias: x*w, create=True).start()
        self.addCleanup(patch.stopall)

    def serve(self, data):
        x = self.modules["input_layernorm"](data)
        y, bias = self.modules["in_proj_qkvz"](x)
        z, extra = self.modules["in_proj_ba"](x)
        self.assertIsNone(bias)
        self.assertIsNone(extra)
        return x, y, z

    def run_frame(self, data, starts):
        result, checks = probe.qualify(self.modules, self.cache, starts, len(data), lambda: self.serve(data))
        self.assertTrue(all("forward" not in vars(m) for m in self.modules.values()))
        self.assertTrue(all(probe.equal(x, y) for x, y in zip(result, self.serve(data))))
        return result, checks

    def test_select_uses_runner_order_and_keeps_mtp_rows(self):
        batch, schedule = rt(self.prompt)
        selected = probe.select(schedule.scheduled_new_reqs, batch, [0, 2, 514],
                                schedule.num_scheduled_tokens, self.allowed)
        self.assertEqual(selected, [probe.Span("new", probe.digest(self.prompt), 1, 2)])
        for kw in [dict(lora_request=True), dict(mm_features=["image"]), dict(prompt_embeds=object()),
                   dict(num_computed_tokens=0), dict(num_computed_tokens=probe.END)]:
            self.assertFalse(probe.select([req("new", self.prompt, **kw)], batch,
                                         [0, 2, 514], schedule.num_scheduled_tokens, self.allowed))
        changed = self.prompt.copy()
        changed[-1] += 1
        self.assertFalse(probe.select([req("new", changed)], batch, [0, 2, 514],
                                      schedule.num_scheduled_tokens, self.allowed))
        with self.assertRaises(RuntimeError):
            probe.select(schedule.scheduled_new_reqs, batch, [0, 2, 513],
                         schedule.num_scheduled_tokens, self.allowed)

    def test_compact_mixed_tail_and_aliases(self):
        _, status = self.run_frame(self.rows, [2])
        self.assertEqual(set(status.values()), {"build"})
        data = torch.cat((self.rows, self.rows[2:258], self.rows[0:7]))
        result, status = self.run_frame(data, [2, 514])
        self.assertEqual(set(status.values()), {"served_exact"})
        self.assertEqual([len(c.args[0]) for c in self.gemm.call_args_list], [265, 265])
        for item in result:
            item.zero_()
        _, status = self.run_frame(data, [2, 514])
        self.assertEqual(set(status.values()), {"served_exact"})
        with self.assertRaises(RuntimeError):
            probe.compact(self.rows, [2, 100], self.rows[2:258], lambda x: x)

    def test_rejects_non_cache_row_drift_and_stale_input(self):
        self.run_frame(self.rows, [2])
        def changed(x, weight, bias):
            fresh = x*weight
            if int(weight.item()) == 3:
                fresh[0, 0] += 1  # MTP row outside the restored range
            return fresh
        self.gemm.side_effect = changed
        _, checks = self.run_frame(self.rows, [2])
        self.assertEqual(checks["in_proj_qkvz"], "frame_mismatch")
        self.assertEqual(checks["in_proj_ba"], "served_exact")
        data = self.rows.clone()
        data[4, 0] *= -1
        _, checks = self.run_frame(data, [2])
        self.assertEqual(set(checks.values()), {"input_mismatch"})
        self.assertFalse(probe.equal(torch.tensor([0.]), torch.tensor([-0.])))

    def test_hooks_removed_on_exception_and_no_partial_publication(self):
        def fail():
            self.serve(self.rows)
            raise ValueError("late layer")
        with self.assertRaises(ValueError):
            probe.qualify(self.modules, self.cache, [2], 514, fail)
        self.assertFalse(self.cache)
        self.assertTrue(all("forward" not in vars(m) for m in self.modules.values()))

    def test_text_packed_in_runner_embeddings_vs_soft_prompts_and_graph(self):
        batch, schedule = rt(self.prompt)
        ctx = NS(cudagraph_runtime_mode=NS(name="NONE"), capturing=False)
        group = NS(rank_in_group=0)
        ids = torch.tensor([11, 12] + self.prompt[probe.APC:probe.APC+512])
        pos = torch.stack([ids, ids, ids])
        root = NS(input_batch=batch, input_ids=NS(gpu=ids), inputs_embeds=NS(gpu=self.rows),
                  supports_mm_inputs=True, query_start_loc=NS(np=[0, 2, 514]))
        root._model_forward = lambda n, i, p, a, embeds: self.serve(embeds)
        root.execute_model = lambda s, embeds: root._model_forward(514, None, pos, None, embeds)
        log = StringIO()
        def acl(_, output):
            output._obj.value = 2
            return 0
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {
                "vllm.distributed": NS(get_tp_group=lambda: group),
                "vllm.forward_context": NS(get_forward_context=lambda: ctx),
            }))
            stack.enter_context(patch.dict(probe.os.environ, Q38_APC_MTP_DIR=str(Path.cwd()),
                                          Q38_APC_MTP_INPUTS="fixture"))
            stack.enter_context(patch.object(probe, "fixture", return_value=(self.allowed, self.tail)))
            stack.enter_context(patch.object(probe, "bind", return_value=self.modules))
            stack.enter_context(patch.object(torch, "npu", NS(current_device=lambda: 0,
                                         is_current_stream_capturing=lambda: False), create=True))
            stack.enter_context(patch.object(probe.ctypes, "CDLL",
                                        return_value=NS(aclrtGetPhyDevIdByLogicDevId=acl)))
            stack.enter_context(patch.object(Path, "open", return_value=log))
            stack.enter_context(patch.object(Path, "read_bytes", return_value=b"source"))
            probe.attach(root)
            root.execute_model(schedule, self.rows)
            root.execute_model(schedule, self.rows.clone())  # user supplied soft vector
            root.execute_model(schedule, self.rows)
            ctx.cudagraph_runtime_mode.name = "FULL"
            root.execute_model(schedule, self.rows)
            ctx.cudagraph_runtime_mode.name = "NONE"
            ids[5] += 1
            with self.assertRaisesRegex(RuntimeError, "wrong live span"):
                root.execute_model(schedule, self.rows)
        events = [json.loads(e) for e in log.getvalue().splitlines()]
        self.assertEqual([e["event"] for e in events], ["init", "build", "trial"])
        self.assertEqual(events[-1]["spans"][0]["packed"], 2)
        self.assertEqual(events[-1]["spec_requests"], 1)

    def test_disabled_has_no_worker_dependency(self):
        with patch.dict(probe.os.environ, clear=True):
            probe.register()


class Evidence(unittest.TestCase):
    def test_sse_reconstruction_checks_tokens_after_receipt_hash(self):
        files = {}
        prompts = [[i] for i in range(34)]
        for i, key in enumerate(audit.KEYS):
            root = Path("client")/key
            msg = dict(model="qwen38-27b", prompt=prompts[i], temperature=0, top_p=1, seed=0, n=1,
                       min_tokens=512, max_tokens=512, ignore_eos=True, stream=True, return_token_ids=True,
                       stream_options={"include_usage": True})
            usage = dict(prompt_tokens=32768, completion_tokens=512,
                         prompt_tokens_details={"cached_tokens": 0 if i == 0 else 16128})
            delta = dict(id=key, choices=[dict(index=0, token_ids=[i]*512, finish_reason="length")],
                         usage=usage)
            raw = files[root/"request.json"] = json.dumps(msg).encode()
            wire = files[root/"response.sse"] = b"data: "+json.dumps(delta).encode()+b"\n\ndata: [DONE]\n"
            files[root/"receipt.json"] = json.dumps(dict(
                key=key, http_status=200, error=None, request_sha256=audit.sha(raw), sse_sha256=audit.sha(wire),
                output_token_ids=[i]*512, response_id=key, submit_ns=i, done_ns=i+1 if i < 2 else 50)).encode()
        with patch.object(Path, "read_bytes", lambda p: files[p]):
            self.assertEqual(len(audit.read_client(Path("client"), prompts)), 34)
            key = Path("client/request-00/receipt.json")
            rec = json.loads(files[key])
            rec["output_token_ids"][1] = 50
            files[key] = json.dumps(rec).encode()
            with self.assertRaisesRegex(ValueError, "stream or APC"):
                audit.read_client(Path("client"), prompts)

    def test_measured_tp4_intersection_only(self):
        ranks = []
        cases = {"warmup-01": dict(response="warm", prompt="aaa"), "request-14": dict(response="q", prompt="bbb")}
        for rank in range(4):
            info = dict(rank=rank, pid=rank+100)
            init = dict(info, event="init", logical=rank, physical=rank+2, inputs=audit.FROZEN,
                        tail="tail", source="src", apc=16128, end=16384, graph="FULL_DECODE_ONLY", mtp=1)
            build = dict(info, event="build", checks=dict.fromkeys(probe.MODULES, "build"),
                         spans=[dict(rid="warm-0", prompt="aaa", slot=0, packed=0)], spec_requests=0, width=8064)
            trial = dict(info, event="trial", checks=dict.fromkeys(probe.MODULES, "served_exact"),
                         spans=[dict(rid="q-0-A0bb3322", prompt="bbb", slot=1, packed=2)], spec_requests=1, width=8064)
            ranks.append([init, build, trial])
        def assess():
            return audit.inspect(ranks, cases, "src", "tail")
        self.assertEqual(assess()["all_three_exact_requests"], 1)
        ranks[3][-1]["checks"]["in_proj_ba"] = "frame_mismatch"
        self.assertEqual(assess()["all_three_exact_requests"], 0)
        self.assertEqual(assess()["measured_projection_requests"], 1)
        ranks[2][-1]["checks"]["in_proj_qkvz"] = "frame_mismatch"
        self.assertEqual(assess()["measured_projection_requests"], 0)
        self.assertEqual(assess()["tp4_reused_rows"]["input_layernorm"], 256)
        ranks[2][-1]["spans"][0]["packed"] = 1
        with self.assertRaises(ValueError):
            assess()


if __name__ == "__main__":
    unittest.main()
