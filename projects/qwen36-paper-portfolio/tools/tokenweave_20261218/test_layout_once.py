"""Offline placement tests. Requires numpy, no serving stack or device."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import numpy as np

import audit_layout as audit
import layout_entry as entry
import tw_layout as layout
from tw_observe import digest


class Batch:
    def __init__(self,length):
        self.req_ids = list(range(32))
        self.req_id_to_index = {i:i for i in self.req_ids}
        self.num_prompt_tokens = [length]*32
        self.num_computed_tokens_cpu = [length+i for i in self.req_ids]
        self.num_tokens_no_spec = [i+1 for i in self.num_computed_tokens_cpu]
        self.spec_token_ids = [[i+40] for i in self.req_ids]
        self.req_output_token_ids = [[i+80]*(i+1) for i in self.req_ids]
        self.num_accepted_tokens_cpu = [1+i%2 for i in self.req_ids]
        self.token_ids_cpu = np.zeros((32,length+34),dtype=np.int32)
        for i in self.req_ids:
            self.token_ids_cpu[i,length:length+i+1] = self.req_output_token_ids[i]
            self.token_ids_cpu[i,length+i+1] = i+40
        self.is_token_ids = np.ones_like(self.token_ids_cpu,dtype=bool)
        self.blocks = np.arange(96).reshape(32,3)
        table = NS(get_numpy_array=lambda:self.blocks,num_blocks_per_row=[3]*32)
        self.block_table = NS(block_tables=[table])
        self.prev_req_id_to_index = {i:31-i for i in self.req_ids}
        self.prev_sampled_token_ids = object()
        self.is_pooling_model = False
        self.break_field = None

    def swap_states(self,i,j):
        for name in ("req_ids","num_prompt_tokens","num_computed_tokens_cpu","num_tokens_no_spec",
                     "spec_token_ids","req_output_token_ids","num_accepted_tokens_cpu"):
            if name!=self.break_field:
                a = getattr(self,name)
                a[i],a[j] = a[j],a[i]
        self.req_id_to_index[self.req_ids[i]] = i
        self.req_id_to_index[self.req_ids[j]] = j
        for name in ("token_ids_cpu","is_token_ids","blocks"):
            if name!=self.break_field:
                a = getattr(self,name)
                a[[i,j]] = a[[j,i]]


def fixture(length):
    batch = Batch(length)
    runner = NS(input_batch=batch,requests={i:NS(prompt_token_ids=[i]*length) for i in batch.req_ids},
                num_spec_tokens=1,cache_config=NS(mamba_cache_mode="align"),use_async_scheduling=False,
                num_accepted_tokens_event=Mock())
    out = NS(num_scheduled_tokens={i:2 for i in batch.req_ids},total_num_scheduled_tokens=64,
             scheduled_spec_decode_tokens={i:[i+40] for i in batch.req_ids})
    return runner,out


class TestLayout(unittest.TestCase):
    def test_once_and_binding(self):
        for length in (32768,65536):
            runner,out = fixture(length)
            previous = layout.plan(out)
            cases = {"warm1":{},"warm2":{}}
            cases.update({digest(r.prompt_token_ids):dict(ids=[i+80]*512)
                          for i,r in runner.requests.items()})
            rec = layout.place(runner,out,length)
            self.assertEqual(layout.plan(out),previous)
            self.assertIsNone(layout.place(runner,out,length))
            runner.num_accepted_tokens_event.synchronize.assert_called_once()
            self.assertGreater(rec["swaps"],0)
            rows = [[digest(runner.requests[i].prompt_token_ids),length+i,2,1]
                    for i in runner.input_batch.req_ids]
            results = [[1,False,"","",digest([i+40])] for i in runner.input_batch.req_ids]
            frame = dict(rows=rows,results=results)
            starts = audit.validate(rec,frame,cases,length)
            self.assertEqual(sorted(starts.values()),list(range(2,34)))
            results[1][-1] = "drift"
            with self.assertRaises(ValueError):
                audit.validate(rec,frame,cases,length)

    def test_no_intervention(self):
        runner,out = fixture(32768)
        b = runner.input_batch
        b.num_computed_tokens_cpu[3] = 100
        self.assertIsNone(layout.place(runner,out,32768))
        b.num_computed_tokens_cpu[3] = 32771
        out.scheduled_spec_decode_tokens[25] = []
        self.assertIsNone(layout.place(runner,out,32768))
        out.scheduled_spec_decode_tokens[25] = [65]
        b.req_ids.pop()
        self.assertIsNone(layout.place(runner,out,32768))
        self.assertEqual(b.req_ids,list(range(31)))
        runner.num_accepted_tokens_event.synchronize.assert_not_called()

    def test_failed_swap(self):
        for name in ("blocks","num_accepted_tokens_cpu","spec_token_ids","token_ids_cpu"):
            runner,out = fixture(32768)
            runner.input_batch.break_field = name
            with self.assertRaises(RuntimeError):
                layout.place(runner,out,32768)
        runner,out = fixture(32768)
        runner.use_async_scheduling = True
        with self.assertRaises(RuntimeError):
            layout.place(runner,out,32768)

    def test_original_entry_unchanged(self):
        src = entry.HERE/"mp_run.py"
        if not src.is_file():
            src = entry.HERE.parent/"mixed_q38_20261218"/"mp_run.py"
        mp = entry.q64.load(src,entry.q64.MP)
        mp.HERE = entry.HERE
        h = NS(sha=entry.digest,check=entry.check,BASE="base",EXEC=entry.HERE)
        h.command = lambda *a: ["--port","1"]
        for role in ("Aobs","Bobs"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)/role
                root.mkdir()
                (root.parent/"window.json").write_text("{}")
                ctx = NS(h=h,mp=mp,length=32768,original=[],pins={},env_sha="env",
                         baseline="old",scope=root.parent)
                plan,files = entry.expected(ctx,root,role,1)
                env,pins = mp.stage(h,root,plan["spec"])
                entry.q64.check_site(root,files)
                self.assertEqual((env,pins),(plan["plugin_env"],plan["plugin_hashes"]))
                self.assertEqual("Q38_WEAVE_MODE" in env,role=="Bobs")
                self.assertEqual(plan["launcher_sha"],entry.digest(entry.__file__))
                self.assertNotIn("q38_layout",json.dumps(entry.base.spec(role,32768)))
                self.assertEqual(env["Q38_LAYOUT"],str(root/"q38_layout"))


if __name__=="__main__":
    unittest.main()
