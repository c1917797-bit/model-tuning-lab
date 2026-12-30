"""Tiny local admission, real original workload and pricing, isolated test-only quotes."""

from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from switch_ascend_engine_cases import _fixture, inv
from switch_rewrite_preflight_cases import prepare_test

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_arch
    import switch_ascend_review as review
    import switch_checkpoint as checkpoint
    import switch_concurrent_source as sources
    from switch_trial import digest


def _rates(offset):
    return [
        dict(
            batch=b,
            prefill_tps=5000 + b + offset,
            decode_tps=1000 + b + offset,
            draft_tps=0,
            startup_ns=2000000,
            release_ns=1000000,
            group_ns=250000,
        )
        for b in (1, 5, 8, 16)
    ]


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prefix = patch.object(sys, "path", [SCRIPTS, *sys.path])
        prefix.start()
        cls.addClassCleanup(prefix.stop)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = cls.root = Path(tmp.name)
        version = "0.30.0"
        _fixture(root / "image", version)
        image = inv.inspect_image(root / "image")
        # Keep the synthetic inventory private. Do not waive the source-hash check.
        registry = root / "registry.json"
        registry.write_text(json.dumps({version: image}))
        swap = patch.object(review.launch, "REGISTRY", registry)
        swap.start()
        cls.addClassCleanup(swap.stop)
        _, profiles = prepare_test(root)
        refs = {}
        for side, role in (("source", "old"), ("target", "new")):
            (root / role / "generation_config.json").write_text(json.dumps({"eos_token_id": 257}))
            profile = profiles[role]
            profile.pop("synthetic")
            profile["model"]["framework"] = "vllm=0.30.0|vllm_ascend=0.30.0|cann=9.2.1"
            profile["baseline"]["dp"] = 4
            profile["hardware"].update(devices=4, tp_group_size=4)
            info = checkpoint.inventory(root / role)
            arch = switch_arch.inspect_config(root / role)
            profile["model"]["layer_types"] = arch["layer_types"]
            refs[side] = checkpoint.pin(info, profile["model"]["name"], "test")
        case = profiles["new"]
        case["space"] = {k: [v] for k, v in case["baseline"].items()}
        case["space"]["prefill_chunk"].extend((512, 2048))
        case.update(
            checkpoints=refs,
            price=dict(prefill_tps=10000, decode_tps=5000, setup_s=1, card_seconds=1000000),
        )
        catalog = dict(
            source_sha256=arch["sha256"],
            target_sha256=arch["sha256"],
            checkpoints_sha256=digest(refs),
            target_references=[digest(w) for w in case["workloads"]],
            reviewed=True,
            evidence="isolated shape test",
            cost_unit="hours",
            interactions=[],
            options={"reuse": dict(mode="reuse", cost=0, covers=arch["nodes"])},
        )
        cls.base = dict(
            case=case,
            catalog=catalog,
            old=profiles["old"],
            image=image,
            archive_sha256=sha256(review.delivery.build()).hexdigest(),
            hardware_sha256=digest("test hardware"),
            old_best_evidence_sha256=digest("test incumbent"),
            quotes=dict(
                old_best=_rates(1),
                new_native=_rates(2),
                candidates=[
                    dict(config=dict(case["baseline"], prefill_chunk=b), batches=_rates(b))
                    for b in (512, 2048)
                ],
            ),
        )

    def cli(self, data, name):
        args = []
        for key, value in data.items():
            if isinstance(value, dict):
                path = self.root / (key + ".json")
                path.write_bytes(json.dumps(value).encode())
                value = str(path)
            args.extend(["--" + key.replace("_", "-"), value])
        out = self.root / name
        args.extend(["--out", str(out)])
        pair = ["--source", str(self.root / "old"), "--target", str(self.root / "new")]
        stream = StringIO()
        with redirect_stdout(stream), patch.object(review.launch, "Engine") as blocked:
            review.main(args + pair)
            blocked.assert_not_called()
        report = json.loads(stream.getvalue())
        actual = json.loads(out.read_bytes())
        self.assertEqual(actual, review.draft(**data))
        self.assertEqual(report["draft_sha256"], digest(actual))
        self.assertTrue(report["prepriced"])
        self.assertFalse(report["device_requested"] or report["deployment_permitted"])
        self.assertNotIn("review_sha256", report)
        self.assertEqual(actual["workload_sha256"], review.dataset.inspect()["workload_sha256"])
        self.assertEqual(
            set(report["estimated_card_ns"]), {digest(c["config"]) for c in actual["candidates"]}
        )
        self.assertTrue(all(x > 0 for x in report["estimated_card_ns"].values()))
        with self.assertRaises(FileExistsError):
            review.main(args)
        return report

    def test_cli_preprices_both_candidates_over_original_workload(self):
        fixed = self.cli(self.base, "draft.json")
        self.assertNotIn("concurrent_reserve_ns", fixed)
        data = deepcopy(self.base)

        def source(v):
            return dict(schema="switch-completion-source/v1", version=v, sources=sources.SOURCES[v])

        service = data["case"]["concurrent_validation"] = dict(
            aliases={name: digest(name) for name in ("new_optimized", "new_native", "old_best")},
            session_s=30,
            cleanup_s=5,
            timeout_s=2,
            source=source("0.30.0"),
        )
        both = self.cli(data, "combined.json")
        for k, ns in fixed["estimated_card_ns"].items():
            self.assertEqual(both["concurrent_reserve_ns"][k], 48 * 4 * 30 * 10**9)
            self.assertEqual(both["estimated_card_ns"][k], ns + both["concurrent_reserve_ns"][k])
        for edit in (dict(source=source("0.23.0")), dict(patch_sha256=digest("unreviewed"))):
            data["case"]["concurrent_validation"] = dict(service, **edit)
            with self.assertRaisesRegex(ValueError, "different concurrent"):
                review.draft(**data)

    def test_chunk_override_and_patch_are_bound_only_to_optimized_arm(self):
        data = deepcopy(self.base)
        data["case"]["chunked_prefill"] = False
        data["quotes"]["candidates"][1]["config"]["chunked_prefill"] = True
        a = review.draft(**data)
        patch_pin = digest("isolated patch")
        b = review.draft(**data, patch_sha256=patch_pin)
        image, package = data["image"], data["archive_sha256"]
        for arm in ("old_best", "new_native"):
            self.assertEqual(a[arm], b[arm])
            self.assertEqual(a[arm]["runtime_sha256"], review.host.identity(image, package))
        for i, row in enumerate(b["candidates"]):
            cfg = row["config"].copy()
            cfg.pop("chunked_prefill", None)
            pin = review.host.candidate_identity(image, package, cfg, bool(i), patch_pin)
            self.assertEqual(row["runtime_sha256"], pin)
            self.assertNotEqual(a["candidates"][i]["runtime_sha256"], pin)
        data["quotes"]["old_best"][0]["decode_tps"] = 0
        self.assertGreater(a["old_best"]["batches"][0]["decode_tps"], 0)

    def test_missing_or_unbound_pricing_and_invalid_treatments_fail_closed(self):
        mutations = (
            lambda x: x.update(hardware_sha256=None),
            lambda x: x.update(hardware_sha256=digest(["unbound", x["case"]["hardware"]])),
            lambda x: x.update(old_best_evidence_sha256="0" * 64),
            lambda x: x.update(archive_sha256=digest("other checkout")),
            lambda x: x["image"]["worker_pins"].update(worker=digest("drift")),
            lambda x: x["old"].update(scope="cpu_diagnostic"),
            lambda x: x["old"]["hardware"].update(devices=8),
            lambda x: x["quotes"].pop("old_best"),
            lambda x: x["quotes"]["old_best"].pop(),
            lambda x: x["quotes"]["new_native"].reverse(),
            lambda x: x["quotes"]["candidates"][1]["batches"][1].update(decode_tps=0),
            lambda x: x["quotes"]["candidates"][0]["config"].update(mtp=1),
            lambda x: x["quotes"]["candidates"][0]["config"].update(prefix_cache=1),
            lambda x: x["quotes"]["candidates"][0].update(config=x["case"]["baseline"]),
            lambda x: x["quotes"]["candidates"][0]["config"].update(prefill_chunk=2048),
            lambda x: x["quotes"]["candidates"][1].update(runtime_sha256=digest("forged")),
            lambda x: x["quotes"].update(approved=True),
        )
        for index, mutate in enumerate(mutations):
            data = deepcopy(self.base)
            mutate(data)
            with self.subTest(index=index), self.assertRaises(ValueError):
                review.draft(**data)

    def test_invalid_rate_locates_candidate_and_batch_before_prepricing(self):
        data = deepcopy(self.base)
        data["quotes"]["candidates"][1]["batches"][2].pop("startup_ns")
        with patch.object(review.dispatch, "prepare") as prepare:
            with self.assertRaisesRegex(ValueError, r"new_optimized\[1\] batch 8"):
                review.draft(**data)
            prepare.assert_not_called()
        path = self.root / "duplicate.json"
        path.write_text('{"batch": 1, "batch": 5}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            review._read(path)


if __name__ == "__main__":
    unittest.main()
