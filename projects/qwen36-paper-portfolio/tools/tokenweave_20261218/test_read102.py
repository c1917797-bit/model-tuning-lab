"""Synthetic input only. No NPU, PyTorch or access to a service owner."""
from copy import deepcopy
import json
import struct
import unittest
from unittest import mock
from pathlib import Path

import read102 as r


def enc(x):
    return json.dumps(x, separators=(",", ":")).encode()


def h(i):
    return r.sha(bytes([i])*r.CELL)


def capture():
    data = {}
    meta = dict(rank=0, step=2, layer=0, slots=[7, 8], accepted=[1],
                cache_shape=[12, 12, 128, 128], cache_stride=[200000, 16384, 128, 1],
                a_sha=h(99), scale=0.125, tensors={})
    def add(name, raw, shape, dtype):
        data["s2-l0/"+name+".bin"] = raw
        meta["tensors"][name] = dict(shape=shape, dtype="torch."+dtype,
                                     stride=[1]*len(shape), sha256=r.sha(raw))
    for k in ("q", "k", "v", "out", "beta", "g"):
        add(k, bytes(4), [2], "bfloat16")
    for k, values in (("ssm_state_indices", [7, 8]), ("num_accepted_tokens", [1]),
                      ("actual_seq_lengths", [2])):
        add(k, struct.pack("<%di" % len(values), *values), [len(values)], "int32")
    for k, values in (("pre", [1, 0]), ("post", [2, 3, 4])):
        add(k, b"".join(bytes([v])*r.CELL for v in values), [len(values), 12, 128, 128], "float32")
    meta["b_sha"] = meta["tensors"]["post"]["sha256"]
    data["s2-l0/meta.json"] = enc(meta)
    return data, meta


def fixture():
    files, meta = capture()
    a, b, c = ("a"*64, "b"*64, "c"*64)
    L = r.LENGTH
    groups = [i % 2 if i % 4 != 3 else 2 for i in range(64)]
    rows = [[[a, L-15, 15, 0]],
            [[a, L, 2, 1], [b, L-35, 35, 0]],
            [[b, L, 2, 1], [a, L+2, 2, 1], [c, 16000, 8000, 0]],
            [[a, L+3, 2, 1]],
            [[a, L+4, 2, 1], [c, 24000, 8000, 0]]]
    seq = [[[[7], 0]], [[[7, 8], 1], [[4], 0]], [[[4, 5], 1], [[7, 8], 2], [[6], 0]],
           [[[7, 8], 1]], [[[7, 8], 1], [[6], 0]]]
    written = [[1], [2, 3, 4], [5, 6, 7, 8, 9], [10, 11], [12, 13, 14]]
    pre = [None, [1, 0], [4, 0, 2, 3], None, [10, 0]]
    pins = {i: h(i) for i in range(15)}
    head = dict(rank=0, logical=0, physical=2, pid=44, source=h(30), length=L)
    sampler = [enc(head)]
    traces, native, events = [], [], []
    for step, (batch, table, write, before) in enumerate(zip(rows, seq, written, pre), 1):
        choices = []
        for key, _, _, draft in batch:
            ok = step == 2 and key == a
            choices.append([1+int(ok), ok if draft else None, a, b, (a if ok else b) if draft else None])
        sampler.append(enc(dict(step=step, rank=0, rows=batch, results=choices)))
        layout = r.sha(enc([x[:3] for x in batch]))
        states = [[i, "ssm", r.CELL*len(write), pins[1]] for i in r.LAYERS]
        if step == 2:
            states[0][-1] = meta["b_sha"]
        record = dict(step=step, mode="FULL" if step == 4 else "NONE", replay=int(step == 4),
                      sequence=table, metadata_groups=groups, states=states, layout=layout)
        traces.append(enc(record))
        if step == 2:
            states[0][-1] = meta["a_sha"]
        native.append(enc(record))
        if before is None:
            continue
        layers = []
        for layer in r.LAYERS:
            logical = [[[s+groups[layer]*50 for s in slots], d] for slots, d in table]
            changed = step == 2 and layer == 0
            layers.append(dict(layer=layer, logical=logical, changed=changed,
                               header=r.sha(files["s2-l0/meta.json"]) if changed else None,
                               pre=[pins[j] for j in before], post=[pins[j] for j in write]))
        events.append(enc(dict(step=step, rank=0, layout=layout, count=len(before)//2,
                               aligned=True, layers=layers)))
    def fetch(name, digest):
        data = files[name]
        r.need(r.sha(data) == digest, "file SHA")
        return data
    return sampler, traces, native, events, fetch, files


def run(x):
    sampler, traces, native, events, fetch, _ = x
    _, frames = r.sampler(sampler, h(30))
    return r.examine(0, frames, traces, native, events, fetch)[1]


class Read102(unittest.TestCase):
    def test_virtual_four_rank_inventory(self):
        project = Path.cwd()/"D"/"tw102-project"
        name = "tw102-slots.abcde123"
        owner = project.parent.parent/name
        sampler, cache, native, events, _, raw = fixture()
        vfs = {owner/"exit_code": b"0\n"}
        sample = owner/"Bobs"/"q38_observe"/"sample-0.jsonl"
        vfs[sample] = b"\n".join(sampler)
        traces, pins = {}, []
        for rank in range(4):
            folder = owner/"Bobs"/f"slots102-r{rank}"
            meta = dict(r.parse(raw["s2-l0/meta.json"]), rank=rank)
            for key, blob in raw.items():
                vfs[folder/key] = enc(meta) if key.endswith(".json") else blob
            lines = [dict(r.parse(line), rank=rank) for line in events]
            lines[0]["layers"][0]["header"] = r.sha(enc(meta))
            log = b"\n".join(map(enc, lines))
            vfs[folder/"events.jsonl"] = log
            pins.append(r.sha(log))
            key = f"rank-{rank}.jsonl"
            header = dict(rank=rank, logical=rank, physical=rank+2, source=h(30), pid=44+rank,
                          length=r.LENGTH, candidate=True)
            b = b"\n".join([enc(header), *cache])
            vfs[owner/"Bobs"/"q38_cache41"/key] = b
            traces[key] = r.sha(b)
            vfs[owner.parent/"tw60-c1a.XBCWi3SF"/"Aobs"/"q38_cache41"/key] = b"\n".join([b"{}", *native])
        listing = "".join(f"{r.sha(data)}  ./{path.relative_to(owner).as_posix()}\n"
                          for path, data in vfs.items() if owner in path.parents).encode()
        vfs[project/"evidence"] = listing
        doc = dict(owner=name, cache=dict(owner=name, candidate=True, ranks=4, steps=5,
                   source=h(30), trace_sha256=traces), formal=False, slots102=pins, inventory=r.sha(listing))
        vfs[project/"audit.json"] = enc(doc)
        a = r.sha(b"\n".join([b"{}", *native]))
        def listing_for(folder, pattern):
            return (x for x in vfs if folder in x.parents)
        with mock.patch.object(r, "A_PINS", [a]*4), \
                mock.patch.object(Path, "resolve", lambda p, **kw: p), \
                mock.patch.object(Path, "rglob", listing_for), \
                mock.patch.object(Path, "is_file", lambda p: p in vfs), \
                mock.patch.object(Path, "read_bytes", lambda p: vfs[p]):
            result = r.run(project)
            self.assertEqual(result["cases"]["all"], {"match": 576, "unobserved": 192})
            vfs[sample] += b" "
            with self.assertRaisesRegex(ValueError, "file SHA"):
                r.run(project)

    def test_follow_through(self):
        report = run(fixture())
        self.assertEqual(report["cases"]["all"], {"match": 144, "unobserved": 48})
        self.assertEqual(report["cases"]["prior_changed"], {"match": 2})
        self.assertEqual(report["cases"]["preceding_gdn_changed"], {"match": 1})
        self.assertEqual(report["cases"]["prior_accepted"], {"match": 48})
        self.assertEqual(report["cases"]["final_prefill"], {"match": 96})
        self.assertEqual(report["cases"]["reordered"], {"match": 96})
        self.assertEqual(report["changed"][0]["next_from_prefill"], 1)
        self.assertEqual(report["changed"][0]["next_match"], 2)
        self.assertEqual(len(report["captures"]), 1)
        self.assertNotIn(h(1), enc(report).decode())
        self.assertNotIn("a"*64, enc(report).decode())

    def test_wrong_input_after_changed_layer(self):
        case = fixture()
        event = r.parse(case[3][1])
        event["layers"][0]["pre"][2:] = [h(3), h(2)]
        case[3][1] = enc(event)
        report = run(case)
        self.assertEqual(report["cases"]["unused_only"], {"mismatch": 1})
        self.assertEqual(report["cases"]["prior_changed"]["mismatch"], 1)
        self.assertEqual(report["first"][0]["step"], 3)
        self.assertEqual(report["changed"][0]["next_mismatch"], 1)

    def test_migration(self):
        start = r.BLOCK*37-2
        old = dict(step=12, row=0, start=start, emitted=2, q=2)
        before = (41, 40, 2, "p", False)
        labels, outcome = r.selection(old, 13, start+2, 2, 0, [[41, 42], 1], before, "p", "q")
        self.assertEqual(outcome, "match")
        self.assertIn("reset_2_to_1", labels)
        self.assertNotIn("physical_move", labels)
        labels, outcome = r.selection(old, 13, start+2, 2, 0, [[48, 49], 1], before, "q", "p")
        self.assertEqual(outcome, "mismatch")
        self.assertIn("physical_move", labels)
        self.assertIn("unused_only", labels)
        labels, _ = r.selection(old, 13, start+2, 2, 0, [[40, 41], 1], before, "q", "p")
        self.assertIn("depth_unexplained", labels)
        with self.assertRaisesRegex(ValueError, "cursor"):
            r.selection(old, 13, start+1, 2, 0, [[41, 42], 1], before, "p", "q")

    def test_corrupt_rows_or_capture(self):
        case = fixture()
        for change in (lambda e: e["layers"][0]["pre"].__setitem__(1, h(4)),
                       lambda e: e["layers"][0]["post"].__setitem__(1, h(4)),
                       lambda e: e["layers"][0].update(changed=False),
                       lambda e: e["layers"][2]["logical"][0][0].__setitem__(0, 42),
                       lambda e: e.update(layout=h(15))):
            bad = deepcopy(case)
            event = r.parse(bad[3][0])
            change(event)
            bad[3][0] = enc(event)
            with self.assertRaises(ValueError):
                run(bad)
        case[5]["s2-l0/beta.bin"] = bytes(6)
        with self.assertRaisesRegex(ValueError, "file SHA"):
            run(case)

    def test_missing_event_or_false_choice(self):
        case = fixture()
        case[3].pop()
        with self.assertRaisesRegex(ValueError, "missing mixed"):
            run(case)
        item = r.parse(case[0][2])
        item["results"][0][0] = 1
        case[0][2] = enc(item)
        with self.assertRaisesRegex(ValueError, "raw MTP1"):
            run(case)


if __name__ == "__main__":
    unittest.main()
