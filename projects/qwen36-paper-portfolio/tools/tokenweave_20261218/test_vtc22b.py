"""VTC22b worker with real CPU tensors and independent metadata groups."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from test_vtc22 import SRC, metadata, tensors
import vtc22b as v


class Groups(unittest.TestCase):
    def test_pinned_oracle(self):
        src = Path(v.__file__).with_name("vtc22.py").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(sha256(src).hexdigest(),
                         "fdef49e6db2bea0074245c2355da6bb392fea6fb25478edcde417d419a615326")
        with self.assertRaises(RuntimeError):
            v.compile_core(SRC.replace("index_copy_", "index_add_"), "fixture", {"torch":torch})

    def run_case(self, mode, verify=True):
        scope = {"torch":torch}
        exec(SRC,scope)
        donor = scope["AscendGatedDeltaNetAttention"]
        native = donor._forward_core
        compiled = v.compile_core(SRC,"fixture",scope)

        class Target:
            _forward_core = native
            forward = donor.forward

        class Builder:
            num_spec = 1
            def build(self, meta):
                events.append("build")
                return meta

        class Host(Builder):
            build_device_chunk_metadata = False

        class Unknown(Builder):
            pass

        layers = {}
        for i in v.LAYERS:
            obj = Target()
            obj.prefix = f"model.layers.{i}.gdn"
            obj.updates = obj.commits = 0
            layers[obj.prefix] = obj
        capture = False
        events, records, reads = [], [], []
        ctx = NS(no_compile_layers=layers)
        first, second = Builder(), Unknown() if mode == "unknown" else Host()

        def run(scheduler):
            nonlocal capture
            m0, m1 = metadata(), metadata()
            if mode == "reverse":
                m0, m1 = [metadata((4,5),(0,1,2,3)) for _ in range(2)]
            if mode == "opposite":
                m1 = metadata((4,5),(0,1,2,3))
            if mode == "unsorted":
                m1 = metadata((0,2),(1,3,4,5))
            if mode in ("same_obj", "single_live"):
                m1 = m0
            if mode == "incomplete":
                m1.num_decodes = 1
            capture = mode == "captured_meta"
            if mode != "missing":
                first.build(m0)
                if mode == "single_live":
                    second.build(metadata())
                else:
                    (first if mode == "one_builder" else second).build(m1)
                if mode == "repeat":
                    first.build(m0)
                if mode == "unbound_builder":
                    second.build(metadata())
            capture = mode == "captured_call"
            if mode == "replace":
                m1.spec_token_indx = m1.spec_token_indx.clone()
            if mode == "clone":
                m1 = metadata()
            ctx.attn_metadata = {k: (m1 if j % 2 else m0) for j,k in enumerate(layers)}
            if mode == "wrong_receiver":
                ctx.no_compile_layers = dict(layers)
                ctx.no_compile_layers[next(iter(layers))] = object()
            self.assertFalse(reads)
            for j,obj in enumerate(layers.values()):
                events.append(j)
                if j == 3:
                    if mode == "rebuild":
                        second.build(m1)
                    if mode == "overwrite":
                        m1.spec_token_indx.copy_(torch.tensor([1,0]))
                m = ctx.attn_metadata[obj.prefix]
                out, x, y = tensors()
                ref = out.clone()
                if mode == "alias":
                    y = out[:4].unsqueeze(0)
                baseline = NS(updates=0,commits=0)
                native(baseline,m,ref,x,y)
                self.assertIs(obj._forward_core(m,out,x,y),out)
                self.assertTrue(torch.equal(out.view(torch.int16),ref.view(torch.int16)))
            return 57

        def hook(obj, *args, **kw):
            if mode == "mid_core":
                first.build(metadata())
            if mode == "raise":
                obj.updates += 1
                raise RuntimeError("no second submit")
            return compiled(obj,*args,**kw)

        def emit(ev,**info):
            records.append((ev,info))

        orig_cpu = torch.Tensor.cpu
        def read(x):
            events.append("read")
            reads.append(x.numel())
            return orig_cpu(x)

        runner = NS(execute_model=run)
        sched = NS(num_scheduled_tokens={"draft":2,"context":4},
                   scheduled_spec_decode_tokens={"draft":[3]})
        with patch.object(torch,"npu", NS(is_current_stream_capturing=lambda:capture),create=True), \
                patch.object(torch.Tensor,"cpu",read), \
                patch.object(torch.Tensor,"item",side_effect=AssertionError):
            v.bind(torch,runner,layers,donor,Target,Builder,lambda:ctx,hook,emit,verify,Host)
            if mode == "raise":
                with self.assertRaisesRegex(RuntimeError,"no second submit"):
                    runner.execute_model(sched)
                self.assertEqual(sum(m.updates for m in layers.values()),1)
                self.assertEqual(records[0][0],"failure")
                return
            self.assertEqual(runner.execute_model(sched),57)
        self.assertTrue(all(m.updates == m.commits == 1 for m in layers.values()))
        (ev,rec), = records
        self.assertEqual(ev,"mixed")
        self.assertEqual(rec["calls"],list(v.LAYERS))
        self.assertEqual(rec["readbacks"],len(reads))
        self.assertLessEqual(len(reads),1)
        if reads:
            self.assertLess(events.index(0),events.index("read"))
        self.assertFalse(rec["failed"])
        self.assertEqual(rec["checked"],len(rec["hits"]) if verify else 0)
        self.assertEqual(len(rec["hits"])+sum(rec["fallback"].values()),48)
        return rec,reads

    def test_batched_proof_after_all_builds(self):
        for mode in ("normal","reverse","one_builder","repeat","unbound_builder"):
            for verify in (True,False):
                with self.subTest(mode=mode,verify=verify),torch.inference_mode():
                    rec, reads = self.run_case(mode,verify)
                    self.assertEqual(reads,[12])
                    self.assertEqual(rec["hits"],list(v.LAYERS))
                    self.assertEqual(rec["shape"],[2,4,4,0] if mode=="reverse" else [2,4,0,2])

    def test_never_use_stale_proof(self):
        for mode, direct in (("rebuild",3),("mid_core",0)):
            rec,reads = self.run_case(mode)
            self.assertEqual(rec["hits"],list(v.LAYERS[:direct]))
            self.assertEqual(rec["fallback"],{"stale":48-direct})
            self.assertEqual(reads,[12])

    def test_second_non_live_group_cannot_discard_first(self):
        rec, reads = self.run_case("single_live",verify=False)
        self.assertEqual(rec["hits"],list(v.LAYERS))
        self.assertEqual(reads,[6])

    def test_capture_no_builder_and_shared_identity(self):
        for mode,why in (("captured_meta","capture"),("captured_call","capture"),
                         ("missing","no_builder"),("same_obj","stale")):
            rec,reads = self.run_case(mode)
            self.assertEqual(rec["hits"],[])
            self.assertEqual(rec["fallback"],{why:48})
            self.assertEqual(reads,[])

    def test_only_disqualified_group_falls_back(self):
        for mode,why,sz in (("replace","stale",6),("clone","identity",6),
                            ("unsorted","layout",12),("opposite","layout",12),
                            ("unknown","stale",6),("incomplete","unproven",6)):
            with self.subTest(mode=mode):
                rec, reads = self.run_case(mode)
                self.assertEqual(rec["hits"],list(v.LAYERS[::2]))
                self.assertEqual(rec["fallback"],{why:24})
                self.assertEqual(reads,[sz])

    def test_reject_index_mutation_bad_receiver_and_alias(self):
        for mode,why,count in (("overwrite","index",23),("wrong_receiver","identity",1),
                               ("alias","alias",48)):
            rec,reads = self.run_case(mode)
            self.assertEqual(rec["fallback"],{why:count})
            self.assertEqual(reads,[12])

    def test_never_retry_stateful_core(self):
        self.run_case("raise")


if __name__=="__main__":
    unittest.main()
