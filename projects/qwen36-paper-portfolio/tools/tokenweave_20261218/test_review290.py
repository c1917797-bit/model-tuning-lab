"""Local S290 review fixtures. The sealed HTTP replay is never launched."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import call, patch

import review290 as review


ORDER = [11, 12, *range(11)]


def shard(i):
    n = (128,)*10 + (39, 128, 36)
    lost = (7,)*10 + (0, 4, 0)
    pids = [1000 + 4*i + j for j in range(4)]
    guards = [dict(pid=pid, probe=945 << 20, before=953 << 20, during=8 << 20,
                   released=953 << 20) for pid in reversed(pids)]
    return dict(binding=dict(wheel=review.WHEEL, profile=64, index=i, count=n[i],
                             task="GSM8K" if i < 11 else "HumanEval", owner=f"native.{i}"),
                owner=f"tw290-q64-{i:03d}b-gs7k3gki.job", manifest=f"{i:064x}",
                proof=dict(pids=pids, guard=guards, resident=692, cache_tokens=735281,
                           direct_calls=0, mixed_events=0),
                correct=n[i]-lost[i], exact=n[i], tokens=n[i]*2,
                formal=False, same_answers_reuse_frozen_verdict=True)


class Coverage(unittest.TestCase):
    def test_every_contiguous_prefix(self):
        rows = [shard(i) for i in ORDER]
        for count in range(1, 14):
            with self.subTest(count=count):
                result = review.summarize(rows[:count])
                self.assertEqual(result["HumanEval"], dict(correct=124 if count == 1 else 160,
                    exact=128 if count == 1 else 164, tokens=256 if count == 1 else 328,
                    full=count >= 2))
                if count <= 2:
                    self.assertNotIn("GSM8K", result)
                else:
                    n = 1319 if count == 13 else 128*(count-2)
                    self.assertEqual(result["GSM8K"], dict(correct=n-7*min(10, count-2),
                        exact=n, tokens=2*n, full=count == 13))

    def test_order_and_owner_reuse(self):
        rows = [shard(i) for i in ORDER]
        for bad in ([], rows+[rows[0]], rows[1:], rows[:1]+rows[:1], rows[:2]+rows[3:]):
            with self.assertRaises(ValueError):
                review.summarize(bad)
        for owner in ("", rows[0]["owner"], rows[0]["binding"]["owner"], rows[1]["owner"]):
            with patch.dict(rows[1]["binding"], owner=owner), self.assertRaises(ValueError):
                review.summarize(rows[:2])

    def test_binding_types_and_grade_boundaries(self):
        row = shard(11)
        for change in (dict(wheel="old"), dict(profile=32), dict(index=12),
                       dict(task="GSM8K"), dict(count=127)):
            with patch.dict(row["binding"], change), self.assertRaises(ValueError):
                review.summarize([row])
        for change in (dict(correct=True), dict(correct=-1), dict(correct=129),
                       dict(exact=128.0), dict(exact=127), dict(tokens=127),
                       dict(tokens=128*2048+1), dict(tokens=256.0), dict(formal=None),
                       dict(same_answers_reuse_frozen_verdict=1), dict(owner="unrelated")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                review.summarize([dict(row, **change)])
        for correct, tokens in [(0, 128), (128, 2048*128)]:
            review.summarize([dict(row, correct=correct, tokens=tokens)])
        for i in (12, 10):
            rows = [shard(j) for j in ORDER[:ORDER.index(i)+1]]
            rows[-1]["correct"] -= 1
            with self.assertRaises(ValueError):
                review.summarize(rows)

    def test_rank_guards_and_serial_path(self):
        row = shard(11)
        proof = row["proof"]
        pids = proof["pids"]
        for change in (dict(pids=pids+[pids[0]]), dict(pids=[0, *pids[1:]]),
                       dict(pids=[float(pids[0]), *pids[1:]]), dict(guard=proof["guard"][:3]),
                       dict(cache_tokens=735280), dict(resident=691),
                       dict(mixed_events=1), dict(direct_calls=1)):
            with patch.dict(proof, change), self.assertRaises(ValueError):
                review.summarize([row])
        for change in (dict(pid=pids[0]), dict(probe=(945 << 20)-1),
                       dict(before=(953 << 20)-1), dict(during=953 << 20), dict(released=8 << 20)):
            with patch.dict(proof["guard"][0], change), self.assertRaises(ValueError):
                review.summarize([row])


class Receipts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        d = Path(temp.name).resolve()/"continuation-48h-20261226T090302Z.78m6y5ZG"/review.JOB
        d.mkdir(parents=True)
        self.d = d
        (d/"launch.sha256").write_bytes(b"fixture")
        pin = sha256(b"fixture").hexdigest()
        self.ident = dict(folder=review.JOB, launch=pin, wheel=review.WHEEL, order=ORDER,
                          pid=3692029, ticks=747093475)
        self.claim = d.parent/"tw290-claim.json"
        for path in (self.claim, d/"identity.json"):
            path.write_text(json.dumps(self.ident))
        (d/"terminal.json").write_text(json.dumps(dict(completed=ORDER, formal=False,
                                                        review_required=True)))
        self.raw = {}
        for i in ORDER:
            row = shard(i)
            self.raw[i] = (json.dumps(row, sort_keys=True)+"\n").encode()
            (d/f"audit-{i}.json").write_bytes(self.raw[i])
            (d/f"binding-{i}.json").write_text(json.dumps(row["binding"]))
        for mock in (patch.object(review, "PIN", pin), patch.object(review.sp, "run"),
                     patch.object(review.sp, "check_output",
                                  side_effect=lambda argv, timeout: self.raw[int(argv[-1])])):
            mock.start()
            self.addCleanup(mock.stop)

    def test_complete_replay_and_receipts(self):
        result = review.review(self.d, 13)
        review.sp.run.assert_called_once_with(["sha256sum", "--quiet", "-c", "launch.sha256"],
                                              cwd=self.d, check=True)
        self.assertEqual(review.sp.check_output.call_args_list, [
            call([sys.executable, "-B", str(self.d/"serial290.py"), "audit", review.PIN, str(i)],
                 timeout=540) for i in ORDER])
        self.assertEqual([x["index"] for x in result["receipts"]], ORDER)
        for rec in result["receipts"]:
            self.assertEqual(rec["audit"], sha256(self.raw[rec["index"]]).hexdigest())
        self.assertTrue(result["frozen_grades"])
        for key in ("mixed_workload", "formal", "mmlu"):
            self.assertIs(result[key], False)

    def test_identity_and_launch(self):
        for count in (0, 14):
            with self.assertRaises(ValueError):
                review.review(self.d, count)
        self.claim.write_text("{}")
        with self.assertRaises(ValueError):
            review.review(self.d, 1)
        for path in (self.claim, self.d/"identity.json"):
            path.write_text(json.dumps(dict(self.ident, ticks=747093474)))
        with self.assertRaises(ValueError):
            review.review(self.d, 1)
        for path in (self.claim, self.d/"identity.json"):
            path.write_text(json.dumps(self.ident))
        (self.d/"launch.sha256").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            review.review(self.d, 1)
        review.sp.check_output.assert_not_called()

    def test_replay_bytes_and_independent_binding(self):
        path = self.d/"audit-11.json"
        path.write_bytes(self.raw[11]+b" ")
        with self.assertRaises(ValueError):
            review.review(self.d, 1)
        path.write_bytes(self.raw[11])
        (self.d/"binding-11.json").write_text(json.dumps(shard(12)["binding"]))
        with self.assertRaises(ValueError):
            review.review(self.d, 1)

    def test_terminal_needed_only_for_full_review(self):
        terminal = self.d/"terminal.json"
        terminal.write_text(json.dumps(dict(completed=ORDER[:-1], formal=False, review_required=True)))
        with self.assertRaises(ValueError):
            review.review(self.d, 13)
        terminal.write_text(json.dumps(dict(completed=ORDER, formal=False, review_required=True)))
        (self.d/"failure.json").write_text("{}")
        with self.assertRaises(ValueError):
            review.review(self.d, 13)
        self.assertFalse(review.review(self.d, 12)["paired"]["GSM8K"]["full"])


if __name__ == "__main__":
    unittest.main()
