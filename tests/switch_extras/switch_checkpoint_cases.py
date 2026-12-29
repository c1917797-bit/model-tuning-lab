"""Independent, tiny local binary checkpoints. No torch, downloads or devices."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    from switch_arch import inspect_config
    from switch_transition import assess
    from switch_trial import digest
finally:
    sys.path.pop(0)


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def weights(path, *, wrong=False, vocab_size=6):
    shapes = {"model.embed_tokens": [vocab_size, 4], "lm_head": [vocab_size, 4], "model.norm": [4]}
    for part, shape in {
        "self_attn.q_proj": [4, 4],
        "self_attn.k_proj": [2, 4],
        "self_attn.v_proj": [2, 4],
        "self_attn.o_proj": [4, 4],
        "self_attn.q_norm": [2],
        "self_attn.k_norm": [2],
        "input_layernorm": [4],
        "post_attention_layernorm": [4],
        "mlp.gate_proj": [8, 4],
        "mlp.up_proj": [8, 4],
        "mlp.down_proj": [4, 8],
    }.items():
        shapes["model.layers.0." + part] = shape
    if wrong:
        shapes["model.layers.0.self_attn.k_proj"] = [4, 2]
    import math

    n, header = 0, {}
    for key, shape in shapes.items():
        end = n + 4 * math.prod(shape)
        header[key + ".weight"] = dict(shape=shape, dtype="F32", data_offsets=[n, end])
        n = end
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    shard = "model.safetensors"
    (path / shard).write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(n))
    write(path / "model.safetensors.index.json", dict(weight_map={k: shard for k in header}))


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src, self.dst = (self.root / name for name in ("old", "new"))
        for path in (self.src, self.dst):
            path.mkdir()
            write(
                path / "config.json",
                dict(
                    model_type="qwen3",
                    hidden_size=4,
                    intermediate_size=8,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    num_hidden_layers=1,
                    head_dim=2,
                    max_position_embeddings=16384,
                    dtype="float32",
                    vocab_size=6,
                    eos_token_id=1,
                ),
            )
            self.tokens(path)
            weights(path)
        arch = inspect_config(self.dst)
        self.catalog = dict(
            source_sha256=arch["sha256"],
            target_sha256=arch["sha256"],
            reviewed=True,
            evidence="cpu-only",
            cost_unit="hours",
            interactions=[],
            options={"all": dict(mode="reuse", cost=0, covers=arch["nodes"])},
        )
        self.case = json.loads((ROOT / "configs/switch_joint.json").read_text(encoding="utf-8"))
        self.case["model"].update(
            name="target",
            architecture="qwen3",
            config_sha256=arch["sha256"],
            dtype="FP32",
            structure=arch["features"],
            max_position_embeddings=16384,
        )
        self.case["baseline"].update(tp=1, dp=1, pp=1, mtp=0, gdn=0)

    def tokens(self, path, spare=2):
        write(
            path / "tokenizer.json",
            dict(model=dict(type="WordLevel", vocab={"a": 0, "end": 1, "b": spare})),
        )
        write(path / "tokenizer_config.json", dict(eos_token="end"))

    def bind(self):
        import switch_checkpoint as ck

        pair = {
            k: ck.pin(ck.inventory(path), name, "v1")
            for k, path, name in (("source", self.src, "old"), ("target", self.dst, "target"))
        }
        self.case["checkpoints"] = pair
        self.catalog["checkpoints_sha256"] = digest(pair)
        info = ck.inventory(self.dst)
        self.case["model"].update(
            weight_index_sha256=info["weight_index_sha256"], parameter_count=info["parameter_count"]
        )
        return info

    def assess(self):
        return assess(self.case, self.src, self.dst, self.catalog)

    def test_unpinned_directory_must_not_promote_a_renamed_model(self):
        self.case["model"].update(
            name="Qwen4-27B", parameter_count=1, max_position_embeddings=999999
        )
        self.assertEqual(self.assess()["action"], "reject")

    def test_pins_and_metadata(self):
        info = self.bind()
        result = self.assess()
        self.assertEqual(result["action"], "profile_and_tune", result)
        self.assertFalse(result["checkpoints"]["tokenizer_changed"])
        for field, value in (
            ("name", "Qwen4"),
            ("revision", "new"),
            ("parameter_count", 1),
            ("max_position_embeddings", 999999),
            ("weight_index_sha256", digest(1)),
            ("dtype", "BF16"),
        ):
            before = deepcopy(self.case)
            self.case["model"][field] = value
            self.assertEqual(self.assess()["action"], "reject", field)
            self.case = before
        self.case["state_probe"] = dict(weights_sha256=digest(3), vocab_size=info["vocab_size"])
        self.assertIn("state", self.assess()["reason"])
        self.assertEqual(
            assess(self.case, self.src / "config.json", self.dst / "config.json", self.catalog)[
                "action"
            ],
            "reject",
        )

    def test_unchanged_index_and_changed_payload(self):
        self.bind()
        for folder in (self.src, self.dst):
            f = folder / "model.safetensors"
            data = f.read_bytes()
            f.write_bytes(data[:-1] + b"x")
            self.assertEqual(self.assess()["action"], "reject")
            f.write_bytes(data)
        weights(self.dst, wrong=True)
        self.assertIn("shape", self.assess()["reason"])

    def test_tokenizer_bundle_and_review(self):
        self.bind()
        (self.dst / "chat_template.jinja").write_text("different", encoding="utf-8")
        self.assertEqual(self.assess()["action"], "reject")
        self.bind()
        self.assertEqual(self.assess()["action"], "review_tokenizer")
        self.catalog["target_references"] = [digest(["fresh", w]) for w in self.case["workloads"]]
        self.assertEqual(self.assess()["action"], "profile_and_tune")
        for value in (0, 6, True):
            self.tokens(self.dst, value)
            self.assertEqual(self.assess()["action"], "reject")
        self.tokens(self.dst)
        write(self.dst / "tokenizer_config.json", dict(eos_token="b"))
        self.assertIn("eos", self.assess()["reason"])
        (self.dst / "tokenizer_config.json").write_text('{"a":1,"a":2}')
        self.assertIn("duplicate", self.assess()["reason"])
        (self.dst / "tokenizer.json").unlink()
        self.assertEqual(self.assess()["action"], "reject")

    def test_joint_cli_recomputes_bytes_before_replay(self):
        self.bind()
        for k, obj in (("case", self.case), ("catalog", self.catalog)):
            write(self.root / (k + ".json"), obj)
        cmd = [
            sys.executable,
            "-B",
            "scripts/switch_loop.py",
            "joint",
            "plan",
            self.root / "case.json",
            "--source-config",
            self.src,
            "--target-config",
            self.dst,
            "--implementations",
            self.root / "catalog.json",
        ]
        for flag, ok in (("--out", True), ("--replay", True), ("--replay", False)):
            if not ok:
                self.tokens(self.src, 3)
            proc = subprocess.run(
                [*cmd, flag, self.root / "out"], capture_output=True, cwd=ROOT, timeout=60
            )
            self.assertEqual(proc.returncode == 0, ok, proc.stderr)
            if ok:
                report = json.loads((self.root / "out" / "report.json").read_bytes())
                self.assertIn("checkpoints", report["transition"])
                self.assertFalse(report["device_requested"])
        proc = subprocess.run(
            cmd[:6] + ["--out", self.root / "bypass"], capture_output=True, cwd=ROOT, timeout=60
        )
        self.assertIn(b"model pair", proc.stderr)
