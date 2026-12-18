"""Synthetic arithmetic and negative tests. No benchmark inputs are generated."""
from hashlib import sha256
import json
import random
from unittest import TestCase, main
from unittest.mock import MagicMock

from apc_headroom import KV_ROW, bounds, capacity, history, lcp, prefix_profile, receipt


class HeadroomTests(TestCase):
    def test_recorded_history(self):
        result = history()
        self.assertIsNone(result["Q64"])
        q = result["Q32"]
        self.assertEqual((q["after_apc"], q["extra_rows_upper"]), (532480, 8192))
        self.assertEqual((q["native_request_chunks"], q["ideal_request_chunks"]), (96, 96))
        self.assertEqual(q["extra_rows_on_grid"], 0)
        self.assertEqual(q["full_snapshot_restore_kv_bytes"], 64 * q["tail_only_restore_kv_bytes"])

    def test_capacity_round_up(self):
        r = capacity(65536)
        d = r["one_group_min_depth"]
        self.assertLess((d-1)*31, r["duplicate_rows_needed"])
        self.assertGreaterEqual(d*31, r["duplicate_rows_needed"])
        self.assertEqual((r["one_group_page128"], r["one_group_page896"]), (27904, 28672))
        self.assertEqual(r["ideal_16k_residents"], 24)
        self.assertEqual(capacity(32768)["duplicate_rows_needed"], 0)

    def test_nonuniform_apc_and_no_negative_credit(self):
        q = bounds(8192, [0, 2048, 3200, 4096], [1023, 2303, 3100, 8192], 2048, 128)
        self.assertEqual(q["extra_rows_upper"], 128 + 3968)
        self.assertEqual(q["extra_rows_on_grid"], 2048)
        self.assertEqual(q["full_snapshot_restore_kv_bytes"], (2176 + 8064) * KV_ROW)
        for bad in (-1, 8192, True, None):
            with self.assertRaises(ValueError):
                bounds(8192, [bad], [4096], 2048, 128)

    def test_lex_neighbors_against_all_pairs_and_page_sets(self):
        for seed in range(20):
            rng = random.Random(seed)
            rows = [[rng.randrange(3) for _ in range(4)] for _ in range(14)]
            rows = [[x for x in row for _ in range(128)] for row in rows]
            warm, timed = rows[:2], rows[2:]
            peer, early, shared = prefix_profile(warm, timed)
            for i, row in enumerate(timed, 2):
                self.assertEqual(peer[i-2], max(lcp(row, r) for j, r in enumerate(rows) if i != j))
                self.assertEqual(early[i-2], max(lcp(row, r) for r in warm))
            prefixes = [tuple(row[:end]) for row in timed for end in range(128, 513, 128)]
            self.assertEqual(shared, 128 * (len(prefixes) - len(set(prefixes))))
        self.assertEqual(prefix_profile([], [[1, 2]]), ([0], [0], 0))

    def test_request_join_and_usage_tamper(self):
        client = MagicMock()
        directory = client.__truediv__.return_value
        usage = dict(prompt_tokens=2, completion_tokens=512, prompt_tokens_details=dict(cached_tokens=0))
        raw = json.dumps(dict(model="qwen38-27b", prompt=[1, 2], max_tokens=512)).encode()
        sse = b"data: " + json.dumps(dict(usage=usage, id="r")).encode() + b"\n\ndata: [DONE]\n"
        r = dict(key="k", http_status=200, error=None, finish_reasons=["length"],
                 response_id="r", usage=[usage], sse_sha256=sha256(sse).hexdigest(),
                 request_sha256=sha256(raw).hexdigest())
        body = MagicMock()
        body.name = "request"
        body.read_bytes.return_value = raw
        directory.iterdir.return_value = [body]
        def artifact(name):
            obj = MagicMock()
            obj.read_bytes.return_value = sse if name == "response.sse" else json.dumps(r).encode()
            return obj
        directory.__truediv__.side_effect = artifact
        self.assertEqual(receipt(client, "k", [1, 2]), ("r", 0))
        with self.assertRaises(ValueError):
            receipt(client, "k", [2, 1])
        usage["prompt_tokens_details"]["cached_tokens"] = 1
        with self.assertRaises(ValueError):
            receipt(client, "k", [1, 2])


if __name__ == "__main__":
    main()
