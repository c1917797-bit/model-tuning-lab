"""S80 CPU checks. Emulate graph storage and clocks, never start an NPU."""
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from itertools import count
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch as t
import observe79
import piece80 as p


def operands(index, n=3):
    # Keep gaps between heads. A preserve_format clone can lose this stride.
    q = t.empty_strided((1, n, 2, 4), (8*(n+2), 4, 4*(n+2), 1), dtype=t.bfloat16)
    q.copy_(t.arange(q.numel()).reshape_as(q).remainder(8)+index)
    state = t.full((2, 2, 4, 4), float(index)).transpose(-1,-2)
    return q, q+1, q+2, q[..., 0].float(), q[..., 1], state


def compute(q,k,v,g,beta,h):
    return (q+k+v+beta[...,None]).contiguous(), h+g[0,0,0]


def save_group(root, step, group):
    # Exercise the actual S79 metadata and private logical-byte serializer.
    env = dict(_json41=json, _sha41=sha256)
    exec(observe79.LIVE, env)
    n = 3 if group == "tail" else 259
    meta = NS(cu_seqlens_host=(0,n-1,n), chunk_indices_chunk64_host=(0,0,1,0), keep_meta=None)
    saved = []
    for i in range(4):
        x = operands(i,n)
        kw = dict(zip(p.INPUT, x), scale=128**-0.5, prebuilt_meta=meta)
        saved.append(env["_save79"](t, root, step, i, kw, compute(*x)))
    return dict(step=step, rank=1, group=group, occurrence=1 if group=="tail" else 8,
                queries=[n]*48, us=[4.]*48, widths=[n-1,1], saved=saved)


class Device:
    """Keep live addresses across replays and optionally inject one bad return."""
    def __init__(self, fail_at=None):
        self.fail_at = fail_at
        self.stream = NS(wait_stream=lambda other: None)
        self.gdn = NS(_get_fla_gdn_prefill_op=lambda: compute,
                      DeviceOperator=NS(fla_gdn_prefill=self.invoke))
        self.capturing = False
        self.replays = []
        self.last = None

    def invoke(self, **kw):
        args = tuple(kw[k] for k in p.INPUT)
        values = compute(*args)
        if self.capturing:
            self.static, self.outputs = args, values
        return values

    def replay(self):
        self.replays.append(int(self.static[0][0,0,0,0]))
        for target, new in zip(self.outputs,compute(*self.static)):
            target.copy_(new)
        if len(self.replays) == self.fail_at:
            self.outputs[1][0,0,0,0] += 1

    def NPUGraph(self):
        return self

    def current_stream(self):
        return self.stream

    def Stream(self):
        return NS(wait_stream=lambda other: None)

    @contextmanager
    def graph(self, graph, stream):
        self.capturing = True
        try:
            yield
        finally:
            self.capturing = False

    def Event(self, *, enable_timing):
        return NS(record=lambda: None, synchronize=lambda: None, elapsed_time=lambda end: 0.024)

    def synchronize(self):
        pass

    def memory_allocated(self):
        return 1024 if hasattr(self, "static") else 0


def blocks():
    pairs = []
    for i, modes in enumerate(["AB","BA","BA","AB"]*3):
        # Median of pair differences need not equal difference of medians.
        vals = [(10,8),(20,21),(100,12),(90,13)][i%4]
        pairs.append([dict(mode=mode, exact=[[True,True] for _ in range(4)],
                           wall_us=vals[mode=="B"], device_us=10 if mode=="A" else
                           (9 if modes=="AB" else 12)) for mode in modes])
    return pairs


class Samples(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.events = [save_group(self.root, 600, "mixed"), save_group(self.root, 822, "tail")]
        self.pin = self.write(self.events)
        self.row,self.paths = p.dataset(self.root,self.pin,1)[1]
        if sys.version_info < (3,10):
            # Local torch uses Python 3.9. Only finite lists/tuples are zipped here.
            def checked_zip(*seqs, strict=False):
                if strict and len(set(map(len,seqs))) != 1:
                    raise ValueError("zip length")
                return zip(*seqs)
            compat = patch.object(p,"zip",checked_zip,create=True)
            compat.start()
            self.addCleanup(compat.stop)

    def write(self, rows):
        data = b"".join((json.dumps(x)+"\n").encode() for x in rows)
        (self.root/"events.jsonl").write_bytes(data)
        return sha256(data).hexdigest()

    def test_inventory_and_each_independent_seal(self):
        self.assertEqual([x.name for x,_ in self.paths], ["s822-f%d"%i for i in range(4)])
        with self.assertRaises(ValueError):
            p.dataset(self.root,"0"*64,1)
        with self.assertRaises(ValueError):
            p.dataset(self.root,self.pin,3)
        for index in range(4):
            rows = deepcopy(self.events)
            rows[1]["saved"][index]["sha256"] = "0"*64
            with self.subTest(index=index), self.assertRaises(ValueError):
                p.dataset(self.root,self.write(rows),1)
        for bad in (self.events[:1], self.events[1:],
                    [self.events[0],dict(self.row,saved=self.row["saved"][:-1])],
                    [self.events[0],dict(self.row,saved=self.row["saved"][::-1])],
                    [self.events[0],dict(self.row,us=[4.]*47)]):
            with self.assertRaises(ValueError):
                p.dataset(self.root,self.write(bad),1)

    def test_stale_frames_different_descriptors_and_malformed_boundaries(self):
        items = [x for _,x in self.paths]
        p.verify_set(items)
        with self.assertRaises(ValueError):
            p.verify_set(items[:-1])
        for key in ("q","out"):
            bad = deepcopy(items)
            bad[3][key]["sha256"] = bad[0][key]["sha256"]
            with self.assertRaisesRegex(ValueError,"stale"):
                p.verify_set(bad)
        for key in p.INPUT+p.OUTPUT:
            bad = deepcopy(items)
            bad[1][key]["stride"][-1] += 1
            with self.assertRaisesRegex(ValueError,"descriptor"):
                p.verify_set(bad)
        for edits in (dict(keep=[]),dict(cu=[0,0,3]),dict(cu=[0,1,2]),dict(scale=1)):
            with self.assertRaises(ValueError):
                p.verify_set([dict(x,**edits) for x in items])

    def test_materialize_only_inputs_preserving_stride_and_finite_bits(self):
        for index,(folder,meta) in enumerate(self.paths):
            with patch.object(p,"read",wraps=p.read) as loader:
                args = p.materialize(t,"cpu",folder,meta)
            self.assertEqual([c.args[0].stem for c in loader.call_args_list],list(p.INPUT))
            for arg, original in zip(args,operands(index)):
                self.assertEqual((arg.stride(),arg.dtype),(original.stride(),original.dtype))
                self.assertTrue(t.equal(arg,original))
            self.assertTrue(p.compare_input(t,args,meta))
            self.assertEqual(p.compare(t,compute(*args),meta),[True,True])
            self.assertEqual(p.compare(t,compute(*args),self.paths[(index+1)%4][1]),[False,False])
            args[-1][0,0,0,0] += 1
            self.assertFalse(p.compare_input(t,args,meta))
        src = folder/"q.bin"
        src.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError,"digest"):
            p.materialize(t,"cpu",folder,meta)
        bad = t.full(meta["q"]["shape"],float("nan"),dtype=t.bfloat16).view(t.uint8).numpy().tobytes()
        src.write_bytes(bad)
        invalid = deepcopy(meta)
        invalid["q"]["sha256"] = sha256(bad).hexdigest()
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            p.materialize(t,"cpu",folder,invalid)

    def test_replay_changes_inputs_and_preserves_prior_results(self):
        device = Device()
        data = [operands(i) for i in range(4)]
        def kernel(*args):
            return device.invoke(**dict(zip(p.INPUT,args)))
        with patch.object(t,"npu",device,create=True):
            piece = p.Piece(t,kernel,data[0])
            for fixed,source in zip(piece.inputs,data[0]):
                self.assertEqual(fixed.stride(),source.stride())
                self.assertNotEqual(fixed.data_ptr(),source.data_ptr())
            order = [2,0,1,3,2]
            outputs = [piece(*data[i]) for i in order]
            self.assertEqual(device.replays,order)
            for actual, index in zip(outputs,order):
                for x,y in zip(actual,compute(*data[index])):
                    self.assertTrue(t.equal(x,y))
            for i in range(2):
                self.assertEqual(len({result[i].data_ptr() for result in outputs}),len(order))
            args = data[0]
            for malformed in (args[:-1],args+(args[0],),(args[0].contiguous(),)+args[1:],
                              (args[0].float(),)+args[1:],(args[0][:,:1],)+args[1:]):
                with self.assertRaises(ValueError):
                    piece(*malformed)
            self.assertEqual(device.replays,order)

    def bench(self, fail_at=None):
        dev = Device(fail_at)
        def builder(_, lengths, target, *, build_device_metadata):
            self.assertFalse(build_device_metadata)
            self.assertEqual(lengths.tolist(),[0,2,3])
            return NS(keep_meta=None, cu_seqlens_host=(0,2,3), chunk_indices_chunk64_host=(0,0,1,0))
        with patch.object(t,"npu",dev,create=True), patch.object(p,"perf_counter_ns",side_effect=count(0,20000)):
            result = p.bench(t,dev.gdn,builder,"cpu",self.row,self.paths)
        self.assertEqual(dev.replays,[(i+j)%4 for i in [0,1]+list(range(12)) for j in range(4)])
        return result

    def test_full_rotation_uses_each_independent_target_and_both_clocks(self):
        doc = self.bench()
        self.assertTrue(doc["exact"] and doc["warm_ok"] and doc["unchanged"])
        self.assertEqual((doc["capture_us"],doc["extra_bytes"]),(20,1024))
        self.assertEqual(doc["summary"]["checks"],192)
        for mode, value in (("wall",5),("device",6)):
            self.assertEqual(doc["summary"][mode]["graph_us"],value)
        # Replay 14 is the 2nd frame of timed block 1, rotated to original layer 2.
        failed = self.bench(14)
        self.assertTrue(failed["warm_ok"])
        self.assertFalse(failed["exact"])
        self.assertEqual(failed["summary"]["unequal"],1)
        self.assertEqual(failed["blocks"][1][0]["exact"][2],[True,False])
        warm = self.bench(1)
        self.assertFalse(warm["warm_ok"] or warm["exact"])
        self.assertEqual(warm["summary"]["unequal"],0)
        self.paths[3][1]["out"]["sha256"] = "1"*64
        with self.assertRaisesRegex(ValueError,"native vs service"):
            self.bench()


class Timing(unittest.TestCase):
    def test_both_clocks_are_paired_and_no_mismatch_is_dropped(self):
        rows = blocks()
        rows[0][0]["exact"][1][0] = False
        rows[-1][-1]["exact"][2][1] = False
        frozen = deepcopy(rows)
        doc = p.summarize(rows)
        self.assertEqual(rows,frozen)
        self.assertEqual((doc["checks"],doc["unequal"]),(192,2))
        self.assertEqual(doc["wall"],dict(native_us=55,graph_us=12.5,saved_us=39.5,
                                           wins=9,min_order_us=39.5))
        self.assertEqual(doc["device"],dict(native_us=10,graph_us=10.5,saved_us=-0.5,
                                             wins=6,min_order_us=-2))

    def test_reject_bad_counts_arm_order_types_and_invalid_clocks(self):
        for mutate in (lambda x:x.pop(),lambda x:x[1].reverse(),lambda x:x[2].pop(),
                       lambda x:x[0][0]["exact"].pop(),lambda x:x[0][0]["exact"][0].pop(),
                       lambda x:x[0][0]["exact"][0].__setitem__(1,1)):
            data = blocks()
            mutate(data)
            with self.assertRaises(ValueError):
                p.summarize(data)
        for key in ("wall_us","device_us"):
            for bad in (True,0,-0.5,float("nan"),float("inf")):
                data = blocks()
                data[-1][-1][key] = bad
                with self.assertRaises(ValueError):
                    p.summarize(data)


if __name__ == "__main__":
    unittest.main()
