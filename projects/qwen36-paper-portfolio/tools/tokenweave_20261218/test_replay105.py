"""S105 offline ABI and evidence checks. Synthetic tensors exercise a test double only."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase, main, mock, skipIf

import replay105 as r

try:
    import torch as t
except ImportError:
    t = None


def meta():
    return dict(rank=1, step=570, layer=4, slots=[7, 2, 6, 3], accepted=[2, 1],
                scale=0.125, cache_shape=[9, *r.CELL], cache_stride=[200000, 16384, 128, 1],
                a_sha=None, b_sha="e"*64)


class Plan(TestCase):
    def test_controls(self):
        self.assertEqual(list(r.trials([2, 1])), [("original", None), ("repeat", None),
                         ("unused", 0), ("selected", 1), ("unused", 3), ("selected", 2)])
        cfg = r.plan(meta(), 3, 570, 4)
        self.assertEqual(cfg["cache_bytes"], 4*8*200000 + r.SLOT)
        for key, value in (("slots", [7, 2, 6, 7]), ("slots", [7, 2, 9, 3]),
                           ("accepted", [2, 0]), ("accepted", [2, True]),
                           ("cache_stride", [128, 16384, 128, 1]),
                           ("step", 571), ("rank", 2), ("layer", 3), ("scale", float("nan"))):
            with self.assertRaises(ValueError):
                r.plan(dict(meta(), **{key: value}), 3, 570, 4)

    def test_bad_file(self):
        f = Path(r.__file__).resolve()
        with self.assertRaises(ValueError):
            r.read(f, f.stat().st_size, "0"*64)


def recording():
    def ones(*dims):
        return t.ones(*dims, dtype=t.bfloat16)
    pre = t.stack([t.full(r.CELL, float(i)) for i in (5, 6, 7, 8)])
    post = t.stack([t.full(r.CELL, float(i)) for i in (7, 8, 8, 9, 19)])
    out = post[:4, :, 0, :].to(t.bfloat16)
    d = dict(pre=pre, post=post, out=out, q=ones(4, 4, 128), k=ones(4, 4, 128),
             v=ones(4, 12, 128), g=ones(4, 12).float(), beta=ones(4, 12),
             actual_seq_lengths=t.IntTensor([2, 2]), ssm_state_indices=t.IntTensor([7, 2, 6, 3]),
             num_accepted_tokens=t.IntTensor([2, 1]))
    data, fields = {}, {}
    for key, value in d.items():
        b = bytes(r.raw(value.contiguous().view(t.uint8)))
        data[key+".bin"] = b
        fields[key] = dict(shape=list(value.shape), stride=list(value.stride()),
                           dtype=str(value.dtype), sha256=sha256(b).hexdigest())
    # Input q is a slice of a wider tensor. Its physical pitch must survive replay.
    fields["q"]["stride"][0] += 128
    return dict(meta(), b_sha=fields["post"]["sha256"], tensors=fields), data


def prepare(m, data):
    payload = json.dumps(m).encode()
    pin = sha256(payload).hexdigest()
    def read(path, size, digest):
        b = payload if path.name == "meta.json" else data[path.name]
        r.need(size == len(b) and sha256(b).hexdigest() == digest, "test bytes")
        return b
    with mock.patch.object(Path, "stat", return_value=mock.Mock(st_size=len(payload))), \
            mock.patch.object(r, "read", side_effect=read):
        return r.load(t, Path("tw102-test.x"), 3, 570, 4, pin)


def native(q, k, v, state, *, g, beta, scale, actual_seq_lengths, ssm_state_indices,
           num_accepted_tokens):
    # This stand-in tests slot selection, padded storage and destructive writeback.
    r.need(q.stride(0) == 640 and state.stride(0) == 200000 and scale == 0.125, "replay ABI")
    out = t.empty_like(v)
    for i, a in enumerate(num_accepted_tokens.tolist()):
        pair = ssm_state_indices[2*i:2*i+2].tolist()
        x = state[pair[a-1]].clone()
        for j, slot in enumerate(pair):
            state[slot].copy_(x+j+1)
            out[2*i+j].copy_(state[slot, :, 0, :])
    return out


@skipIf(t is None, "CPU PyTorch unavailable")
class Replay(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = t.get_num_threads()
        t.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        t.set_num_threads(cls.threads)

    def test_splice_and_rows(self):
        m, data = recording()
        cfg, specs, host = prepare(m, data)
        record = r.hashes(t, host, 4)
        result = r.replay(t, native, cfg, specs, host, "cpu")
        self.assertEqual(record, r.hashes(t, host, 4))
        audited = r.audit(result, cfg, record)
        self.assertTrue(audited["control_pass"])
        self.assertFalse(audited["numerical_gate_passed"])
        self.assertIsNone(audited["trials"][0]["replaced_matches_a"])
        self.assertEqual(audited["trials"][3]["changed_vs_first"]["out"], [0, 1])
        self.assertEqual(audited["trials"][5]["changed_vs_first"]["post"], [2, 3])
        self.assertEqual(audited["trials"][5]["physical_slot"], 6)
        for mutate in (lambda x: x.pop(), lambda x: x[1].update(arm="unused"),
                       lambda x: x[1]["post"]["original"].__setitem__(1, 1),
                       lambda x: x[3].update(replaced_sha=cfg["b_sha"])):
            bad = deepcopy(result)
            mutate(bad["trials"])
            with self.assertRaises(ValueError):
                r.audit(bad, cfg, record)

    def test_changed_spec_row_recovers_a(self):
        m, data = recording()
        m["a_sha"] = m["b_sha"]
        old = bytearray(data["post.bin"])
        old[r.SLOT+32] ^= 1
        data["post.bin"] = bytes(old)
        m["b_sha"] = m["tensors"]["post"]["sha256"] = sha256(old).hexdigest()
        cfg, specs, host = prepare(m, data)
        result = r.replay(t, native, cfg, specs, host, "cpu")
        audited = r.audit(result, cfg, r.hashes(t, host, 4))
        self.assertFalse(audited["control_pass"])
        self.assertTrue(audited["repeat_exact"])
        self.assertTrue(audited["trials"][0]["replaced_matches_a"])
        self.assertEqual(result["trials"][0]["post"]["recorded"], [0, 1, 0, 0])

    def test_bad_abi(self):
        for key, values in (("actual_seq_lengths", [2, 4]), ("ssm_state_indices", [2, 7, 6, 3]),
                            ("num_accepted_tokens", [1, 2])):
            m, data = recording()
            b = bytes(r.raw(t.IntTensor(values)))
            data[key+".bin"] = b
            m["tensors"][key]["sha256"] = sha256(b).hexdigest()
            with self.assertRaisesRegex(ValueError, "operator indices"):
                prepare(m, data)

    def test_drift_and_signed_zero(self):
        a = t.zeros((2, 1), dtype=t.bfloat16)
        b = a.clone()
        b[1] = -0.0
        self.assertEqual(r.observe(t, a, b, a)["recorded"], [0, 1])
        cfg, specs, host = prepare(*recording())
        count = []
        def noisy(*args, **kw):
            out = native(*args, **kw)
            count.append(1)
            if len(count) == 2:
                out[1, 0, 1] = 3
            return out
        result = r.replay(t, noisy, cfg, specs, host, "cpu")
        audited = r.audit(result, cfg, r.hashes(t, host, 4))
        self.assertFalse(audited["repeat_exact"])
        self.assertFalse(audited["control_pass"])

    def test_cross_request_leak_and_inert_probe(self):
        cfg, specs, host = prepare(*recording())
        def cross(q, k, v, state, **kw):
            leaked = state[7, 0, 0, 0].item() == 0
            out = native(q, k, v, state, **kw)
            if leaked:
                out[3, 0, 7] = 4
            return out
        result = r.replay(t, cross, cfg, specs, host, "cpu")
        audit = r.audit(result, cfg, r.hashes(t, host, 4))
        self.assertTrue(audit["repeat_exact"])
        self.assertFalse(audit["trials"][2]["local"])
        self.assertFalse(audit["control_pass"])
        host["pre"][0].zero_()
        result = r.replay(t, native, cfg, specs, host, "cpu")
        audit = r.audit(result, cfg, r.hashes(t, host, 4))
        self.assertFalse(audit["trials"][2]["perturbation"])
        self.assertFalse(audit["control_pass"])


if __name__ == "__main__":
    main()
