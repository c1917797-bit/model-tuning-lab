"""Offline screening provenance and exact-length feasibility, with private synthetic inputs."""

from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_rewrite_tokenizer_cases as tiny
from switch_ascend_engine_cases import _fixture, inv
from switch_checkpoint_cases import weights

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_screen_source as src
    import switch_ascend_references as refs
    from switch_trial import digest


def workload(n, width=1, output=8):
    return dict(input_tokens=n, output_tokens=output, weight=1, batch=width)


SAFE = ["  Unicode Ω\r\n", "  Unicode β\r\n", "one extra question"]
SECRET = "never return this solution #### 34"
BUSINESS = "<|im_start|>system test<|im_end|><|im_start|>user private request<|im_end|><|im_start|>assistant"


class Source(unittest.TestCase):
    def setUp(self):
        def use(mock):
            mock.start()
            self.addCleanup(mock.stop)

        use(patch.object(sys, "path", [SCRIPTS, *sys.path]))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        use(patch.object(src.grader, "SUBJECTS", ("test_subject",)))
        use(patch.object(src.grader, "MMLU_SIZE", 1))
        use(patch.object(src.grader, "HUMAN_SIZE", 1))
        use(patch.dict(src.PINS, {}))
        use(patch.dict(src.COUNTS, {}))
        use(patch.object(src.fixed, "corpus", return_value={"sample": BUSINESS}))
        self.paths = paths = {k: root / k for k in src.PINS}
        for split, count in (("test", 1), ("dev", 5)):
            folder = paths["mmlu"] / split
            folder.mkdir(parents=True)
            data = "".join(f"{split} {i},1,2,3,4,A\n" for i in range(count))
            (folder / f"test_subject_{split}.csv").write_bytes(data.encode())
        src.PINS["mmlu"] = src.grader.dataset_sha256("mmlu", paths["mmlu"])
        human = dict(
            task_id="HumanEval/0",
            prompt="human reserved",
            entry_point="fn",
            canonical_solution="raise AssertionError()",
            test="raise AssertionError()",
        )
        paths["humaneval"].write_bytes(json.dumps(human).encode())
        src.PINS["humaneval"] = sha256(paths["humaneval"].read_bytes()).hexdigest()
        self.write("gsm8k", ["Held Out"])
        self.write("longbenchv2", ["long reserved"])
        self.write(
            "gsm8k_train",
            [
                *SAFE,
                " Unicode  Ω ",
                "  HELD  OUT",
                "Ｌong reserved",
                "test 0",
                "DEV 4",
                "human reserved",
                BUSINESS,
                "Private Request",
            ],
        )

    def write(self, name, questions):
        data = [dict(question=q, answer=SECRET) for q in questions]
        raw = json.dumps(data) if name == "longbenchv2" else "\n".join(map(json.dumps, data))
        self.paths[name].write_bytes(raw.encode())
        src.PINS[name] = sha256(raw.encode()).hexdigest()
        src.COUNTS[name] = len(questions)

    def test_isolation_and_formatter_parity(self):
        rows, report = src.load(self.paths)
        self.assertEqual(report["rejected"], dict(held_out=7, duplicate=1))
        self.assertEqual(report["retained"], len(SAFE))
        self.assertEqual(len({r["id"] for r in rows}), len(SAFE))
        scorer = src.benchmark._scorer()
        for row, text in zip(rows, SAFE):
            self.assertEqual(set(row), {"prompt", "id"})
            expected, _ = scorer["build_case"]("gsm8k", dict(question=text, answer=SECRET))
            self.assertEqual(row["prompt"], expected)
            self.assertIn(text, row["prompt"])
        self.assertEqual(src.load(self.paths), (rows, report))
        self.assertNotIn(SECRET, json.dumps([rows, report]))
        self.assertNotIn("Unicode", json.dumps(report))

    def test_each_pin_required_and_source_identity_bound(self):
        for name, old in list(src.PINS.items()):
            with self.subTest(name=name), patch.dict(src.PINS, {name: digest(old)}):
                with self.assertRaisesRegex(ValueError, "different"):
                    src.load(self.paths)
        with self.assertRaisesRegex(ValueError, "all pinned"):
            src.load(dict(self.paths, unknown="untrusted"))
        with self.assertRaisesRegex(ValueError, "all pinned"):
            src.load({k: v for k, v in self.paths.items() if k != "humaneval"})
        first = src.load(self.paths)[0]
        self.write("gsm8k", ["held out "])
        second = src.load(self.paths)[0]
        self.assertEqual([x["prompt"] for x in first], [x["prompt"] for x in second])
        self.assertNotEqual(digest(first), digest(second))

    def test_no_independent_or_malformed_rows_fail(self):
        self.write("gsm8k_train", ["test 0", " DEV  4"])
        with self.assertRaisesRegex(ValueError, "no independent"):
            src.load(self.paths)
        self.write("gsm8k_train", ["  "])
        with self.assertRaisesRegex(ValueError, "nonempty question"):
            src.load(self.paths)
        self.write("gsm8k_train", SAFE)
        src.COUNTS["gsm8k_train"] += 1
        with self.assertRaisesRegex(ValueError, "different"):
            src.load(self.paths)

    @unittest.skipUnless(importlib.util.find_spec("tokenizers"), "local tokenizers required")
    def test_frozen_shortage_discovery_and_reference_consistency(self):
        target = tiny.make_bundle(self.root / "model")
        rows = src.load(self.paths)[0]
        short, _, long = [len(row["prompt"].encode()) for row in rows]
        case = dict(workloads=[workload(1, 2), workload(long)])
        original = deepcopy(case)
        summary = src.inspect(target, self.paths, case=case)
        self.assertFalse(summary["complete"])
        self.assertIsNone(summary["requests"][1]["actual"])
        self.assertEqual(summary["requests"][0]["independent_widths"]["1"], [short, long])
        self.assertEqual(summary["requests"][0]["independent_widths"]["16"], [])
        self.assertNotIn("Unicode", json.dumps(summary))
        with self.assertRaises(src.cohort.CohortShortage):
            src.build(target, self.paths, case=case)
        found = src.inspect(target, self.paths, case=case, discover=True)
        self.assertTrue(found["complete"])
        result = src.build(target, self.paths, case=case, discover=True)
        self.assertEqual(case, original)
        self.assertEqual([x["actual"] for x in found["requests"]], [short, long])
        self.assertEqual(result["source_sha256"], found["source_sha256"])
        self.assertEqual(result["screen_source"], found["screen_source"])
        self.assertEqual(result["prompts"], [[r["prompt"] for r in rows[:2]], [rows[2]["prompt"]]])
        pin = digest(result)
        self.assertEqual(result["slots"], refs._slots(result, expected_screen_sha256=pin))
        with self.assertRaisesRegex(ValueError, "independently reviewed"):
            refs._slots(result)
        changed = deepcopy(result)
        changed["screen_source"]["pins"]["gsm8k_train"] = digest("different")
        for expected in (pin, digest(changed)):
            with self.assertRaisesRegex(ValueError, "independently reviewed"):
                refs._slots(changed, expected_screen_sha256=expected)
        del changed["screen_source"]
        with self.assertRaisesRegex(ValueError, "independently reviewed"):
            refs._slots(changed)
        with self.assertRaisesRegex(ValueError, "independently reviewed"):
            refs._slots(changed, expected_screen_sha256=pin)
        case["baseline"] = dict(max_model_len=long + 7)
        self.assertFalse(src.inspect(target, self.paths, case=case, discover=True)["complete"])
        with self.assertRaises(src.cohort.CohortShortage):
            src.build(target, self.paths, case=case, discover=True)

    @unittest.skipUnless(importlib.util.find_spec("tokenizers"), "local tokenizers required")
    def test_four_widths_need_thirty_disjoint_prompts_and_respect_fixed_traffic(self):
        target = tiny.make_bundle(self.root / "model")
        questions = [f"example {i:02}" for i in range(30)]
        self.write("gsm8k_train", questions)
        n = len(src.load(self.paths)[0][0]["prompt"].encode())
        case = dict(workloads=[workload(n, width) for width in (1, 5, 8, 16)])
        exact = src.build(target, self.paths, case=case)
        self.assertEqual(len(exact["input_pins"]), 30)
        self.assertEqual([len(g) for g in exact["slots"]], [1, 5, 8, 16])
        self.write("gsm8k_train", questions[:-1])
        summary = src.inspect(target, self.paths, case=case)
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["requests"][0]["independent_widths"]["16"], [n])
        self.assertEqual(summary["requests"][0]["independent_widths"]["30"], [])
        with self.assertRaises(src.cohort.CohortShortage):
            src.build(target, self.paths, case=case)
        single = workload(n)
        traffic = dict(
            workload_sha256=digest(single), concurrency=30, arrivals_ms=[0] * 30, cache_hit_rate=0
        )
        given = dict(workloads=[single], traffic=[traffic])
        self.assertFalse(src.inspect(target, self.paths, case=given)["complete"])
        with self.assertRaisesRegex(ValueError, "before binding"):
            src.inspect(target, self.paths, case=given, discover=True)

    @unittest.skipUnless(importlib.util.find_spec("tokenizers"), "local tokenizers required")
    def test_joint_capacity_and_cli_private_output(self):
        target = tiny.make_bundle(self.root / "model")
        n = len(src.load(self.paths)[0][0]["prompt"].encode())
        case = dict(workloads=[workload(n), workload(n, 2)])
        info = src.inspect(target, self.paths, case=case, discover=True)
        self.assertFalse(info["complete"])
        self.assertEqual(info["requests"][0]["slots"], 3)
        case_path, out = self.root / "case.json", self.root / "private.json"
        case_path.write_text(json.dumps(case))
        args = ["--target", str(target), "--case", str(case_path)]
        for key, path in self.paths.items():
            args.extend(["--" + key.replace("_", "-"), str(path)])
        stdout = StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(src.main(args), 3)
            self.assertFalse(out.exists())
            case["workloads"] = [workload(n, 2)]
            case_path.write_text(json.dumps(case))
            self.assertEqual(src.main(args), 0)
            with self.assertRaisesRegex(ValueError, "full native reference case"):
                src.main([*args, "--out", str(out)])
            self.assertFalse(out.exists())
            with self.assertRaisesRegex(ValueError, "outside the repository"):
                src._output(src.fixed.ROOT / "scripts" / "blocked.json")
            weights(target, vocab_size=tiny.CONFIG["vocab_size"])
            (target / "generation_config.json").write_text('{"eos_token_id":257}')
            info = refs.checkpoint.inventory(target)
            case.update(
                hardware=dict(devices=1),
                model=dict(name="tiny", config_sha256=info["config_sha256"]),
                checkpoints=dict(target=refs.checkpoint.pin(info, "tiny", "test")),
                baseline=dict(
                    tp=1,
                    dp=1,
                    pp=1,
                    max_model_len=1024,
                    max_num_batched_tokens=1024,
                    max_num_seqs=2,
                    batch=2,
                    prefix_cache=0,
                    mtp=0,
                    graph=0,
                    kv_cache_gib=1,
                    prefill_chunk=1024,
                ),
            )
            case_path.write_text(json.dumps(case))
            self.assertEqual(src.main([*args, "--out", str(out)]), 0)
            with self.assertRaises(FileExistsError):
                src.main([*args, "--out", str(out)])
        self.assertNotIn("Unicode", stdout.getvalue())
        self.assertNotIn(SECRET, stdout.getvalue())
        self.assertNotIn(SECRET, out.read_text())
        result = json.loads(out.read_bytes())
        self.assertEqual(len(result["prompts"][0]), 2)
        pin = json.loads(stdout.getvalue().splitlines()[-1])["screen_cohort_sha256"]
        self.assertEqual(pin, digest(src.build(target, self.paths, case=case)))
        release = "0.30.0"
        _fixture(self.root / "image", release)
        image = inv.inspect_image(self.root / "image")
        registry = self.root / "registry.json"
        registry.write_text(json.dumps({release: image}))
        opts = dict(
            image=image,
            hardware_sha256=digest("hardware"),
            archive_sha256=sha256(refs.host.delivery.build()).hexdigest(),
        )
        with (
            patch.object(refs.host.launch, "REGISTRY", registry),
            patch.object(refs.host.launch, "Engine") as blocked,
        ):
            with self.assertRaisesRegex(ValueError, "independently reviewed"):
                refs.prepare(target, result, **opts)
            contract = refs.prepare(target, result, expected_screen_sha256=pin, **opts)
            self.assertEqual(contract["screen_cohort_sha256"], pin)
            self.assertEqual(contract["slots"], result["slots"])
            self.assertIn("ascend_screen_source", contract["scripts"])
            blocked.assert_not_called()
