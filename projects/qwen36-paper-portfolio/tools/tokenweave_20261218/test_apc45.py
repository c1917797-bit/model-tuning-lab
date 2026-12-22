"""Synthetic audit, with real SSE, independent native enqueues and 4 sample logs."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import apc22 as apc
import apc45 as a
import natural22 as nat
import observe41 as s
import test_apc22 as fixtures


class Scope(unittest.TestCase):
    def test_pins(self):
        for name,pin in {**a.PINS,**a.READERS}.items():
            data = (Path(__file__).parent/name).read_bytes().replace(b"\r\n",b"\n")
            self.assertEqual(a.sha256(data).hexdigest(),pin)
        for key in ("original_gate_passed","ordered_replay_passed","formal",
                    "performance_credit","admission_granted","state_checked"):
            self.assertFalse(a.SCOPE[key])

    def test_pool(self):
        self.assertEqual(a.pool("NPU KV cache size: 735,281 tokens"),735281)
        with self.assertRaises(ValueError):
            a.pool("NPU KV cache size: 1 tokens NPU KV cache size: 2 tokens")

    def test_extra_first_entry_does_not_change_order(self):
        names = {i:k for i,k in enumerate(apc.KEYS)}
        order = [i for i in names if i!=17]
        prefix = [[[i,0,1,0]] for i in order[:28]]
        prefix += [[[28,0,1,0]]] * (1140-len(prefix))
        others = [[i,65536,2,1] for i in order[17:28]]
        tail = [[[i,0,1,0]] for i in order[28:]]
        b = prefix+[others]*9+[[[17,0,7168,0]]]+tail
        r = prefix+[others+[[17,64512,896,0]],[[17,65408,128,0]]]+tail
        result = a.locate(b,r,names)
        self.assertTrue(result["same_worker_order"])
        self.assertEqual(result["slot_zero_based"],11)
        self.assertEqual(result["request"],"request-15")
        self.assertEqual(result["B"]["first_step"],1150)
        self.assertEqual(result["R"]["first_step"],1141)
        self.assertEqual(result["R"]["measured_first_seen_rank"],27)
        self.assertEqual([x["rows"] for x in result["R"]["prefill"]],[896,128])
        with self.assertRaises(ValueError):
            a.locate(b,b,names)
        with self.assertRaises(ValueError):
            a.locate(b,r[:-1],names)


class Wire(unittest.TestCase):
    def test_native_receipts_and_frozen_gate(self):
        data = fixtures.Reopen()
        data.setUp()
        self.addCleanup(data.doCleanups)
        owner,pin = data.observed("Aobs",True)
        ctx,root = data.ctx,owner/"Aobs"
        keys = list(map(apc.obs.token_hash,ctx.prompts))
        ctx.keys = keys[:2]+sorted(keys[2:])
        plan = apc.read(root/"ENTRY_PLAN.json")
        _,files = apc.launch.expected(ctx,root,"Aobs",plan["port"])
        plan["plugin_hashes"]["tw_wave.py"] = "0"*64
        (root/"ENTRY_PLAN.json").write_text(json.dumps(plan))
        (root/"q38_wave").mkdir()
        data.fixture.enqueue(root,"0"*64,keys,1056)
        (root/"server.stderr").write_text("NPU KV cache size: 735,281 tokens")
        with patch.dict(apc.fc.INPUTS,{65536:("synthetic",pin,0)}):
            def reopen():
                return a.ordered_arm(s,apc,nat,ctx,lambda *_:(plan,files),root)
            arm = reopen()
            self.assertEqual(arm["summary"]["admission"]["verified_native_enqueues"],34)
            info = a.metrics(ctx,apc,root,arm)
            self.assertEqual(info["measured_cached"],64512)
            self.assertEqual(info["observed_context_rows"],2032640)
            self.assertEqual(info["hits"]["request-26"]["compatible_prior"][0]["key"],"request-15")
            self.assertFalse(info["cache_block_owner_proven"])
            self.assertIsNone(info["recomputed_metric"])
            self.assertNotIn(keys[28],json.dumps(info))
            self.assertNotIn("output_token_ids",json.dumps(info))
            self.assertEqual(apc.fc.INPUTS[65536][-1],0)
            with self.assertRaisesRegex(ValueError,"raw response or APC"):
                apc.fc.case(root/"client/request-26",dict(ok=True),65536,True)
            core = next((root/"q38_wave").glob("core-*"))
            old = core.read_bytes()
            core.write_bytes(old.replace(b"request-26",b"request-15"))
            with self.assertRaisesRegex(ValueError,"native queue"):
                reopen()
            core.write_bytes(old)
            alt = deepcopy(arm)
            alt["steps"].pop()
            with self.assertRaisesRegex(ValueError,"worker/context"):
                a.metrics(ctx,apc,root,alt)


if __name__=="__main__":
    unittest.main()
