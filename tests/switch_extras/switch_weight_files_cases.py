"""Local synthetic tensors and malformed checkpoints. No model or device access."""

import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_admit
    import switch_weight_files as files
    from switch_trial import digest

    try:
        import torch
        from safetensors.torch import save_file
    except ImportError:
        torch = None
    else:
        import switch_state_capture
finally:
    sys.path.pop(0)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def tensor(start=0, end=4, dtype="F32", shape=None):
    return dict(shape=[1] if shape is None else shape, dtype=dtype, data_offsets=[start, end])


def pack(header, payload=b"abcd"):
    if not isinstance(header, bytes):
        header = json.dumps(header).encode()
    header += b" " * (-len(header) % 8)
    return len(header).to_bytes(8, "little") + header + payload


class WeightFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "checkpoint"
        self.root.mkdir()
        self.index = self.root / "model.safetensors.index.json"
        self.one = self.root / "model.safetensors"
        self.two = self.root / "part2.safetensors"

    def mapping(self, weight_map, n=4):
        self.index.write_bytes(
            json.dumps(dict(metadata=dict(total_size=n), weight_map=weight_map)).encode()
        )

    def reject(self):
        with self.assertRaises(ValueError):
            files.inspect_weights(self.root)

    def test_admission_rejects_overlap_shape_and_pinned_payload_drift(self):
        (self.root / "config.json").write_bytes(b"{}")
        self.mapping(dict(a=self.one.name, b=self.one.name), 8)
        expected = dict(config_sha256=sha(b"{}"), index_sha256=sha(self.index.read_bytes()))
        for header in (dict(a=tensor(), b=tensor()), dict(a=tensor(shape=[2]), b=tensor(4, 8))):
            self.one.write_bytes(pack(header, b"abcdefgh"))
            with self.assertRaisesRegex(ValueError, "offsets"):
                switch_admit.checkpoint(self.root, expected)
            self.reject()
        rows = []
        for payload in (b"abcdefgh", b"abcdefgi"):
            self.one.write_bytes(pack(dict(a=tensor(), b=tensor(4, 8)), payload))
            self.assertEqual(switch_admit.checkpoint(self.root, expected)["shards"], 1)
            rows.append(files.inspect_weights(self.root))
            pinned = dict(expected, shards_sha256=rows[0]["shards_sha256"])
            if len(rows) == 1:
                switch_admit.checkpoint(self.root, pinned)
            else:
                with self.assertRaises(ValueError):
                    switch_admit.checkpoint(self.root, pinned)
        self.assertEqual(rows[0]["index_sha256"], rows[1]["index_sha256"])
        for key in ("weights_sha256", "shards_sha256"):
            self.assertNotEqual(rows[0][key], rows[1][key])

    def test_single_file_exact_hashes_and_metadata(self):
        a, b = "model.layers.0.proj.weight", "model.embed_tokens.weight"
        raw = pack(
            {b: tensor(4, 8, "BF16", [1, 2]), a: tensor(), "__metadata__": {"format": "pt"}},
            b"abcdefgh",
        )
        self.one.write_bytes(raw)
        with patch.object(files, "CHUNK", 2):
            info = files.inspect_weights(self.root)
        self.assertIsNone(info["index_sha256"])
        self.assertEqual(info["shard_hashes"], {self.one.name: sha(raw)})
        self.assertEqual(info["shards_sha256"], digest([[self.one.name, sha(raw)]]))
        self.assertEqual(
            info["tensor_info"][b],
            dict(shape=[1, 2], dtype="BF16", sha256=sha(b"efgh"), shard=self.one.name),
        )
        self.assertEqual(
            info["weights_sha256"],
            digest(
                [
                    [b, [1, 2], "torch.bfloat16", sha(b"efgh")],
                    [a, [1], "torch.float32", sha(b"abcd")],
                ]
            ),
        )
        self.assertEqual(info["weights_unmatched"], [])
        self.assertEqual(info["dtypes"], ["BF16", "F32"])
        self.assertEqual(
            [info[k] for k in ("tensors", "shards", "total_bytes", "parameter_count")], [2, 1, 8, 3]
        )

    @unittest.skipIf(torch is None, "optional CPU PyTorch + safetensors unavailable")
    def test_real_safetensors_matches_state_capture_and_is_independent_of_sharding(self):
        state = {
            "embed": torch.arange(12, dtype=torch.bfloat16).reshape(4, 3),
            "bias": torch.tensor(0.5, dtype=torch.float32),
            "norm": torch.arange(4, dtype=torch.float16),
            "position": torch.arange(5, dtype=torch.int64),
        }
        owner = torch.nn.Module()
        for name, value in state.items():
            owner.register_buffer(name, value)
        expected = switch_state_capture.weights(owner)
        save_file(state, str(self.one))
        self.assertEqual(files.inspect_weights(self.root)["weights_sha256"], expected)
        save_file({"embed": state["embed"]}, str(self.one))
        save_file({k: v for k, v in state.items() if k != "embed"}, str(self.two))
        self.mapping({k: self.one.name if k == "embed" else self.two.name for k in state}, 76)
        result = files.inspect_weights(self.root)
        self.assertEqual(result["weights_sha256"], expected)
        self.assertEqual(result["index_sha256"], sha(self.index.read_bytes()))
        self.assertEqual(result["shards"], 2)
        self.assertEqual(result["parameter_count"], 22)

    def test_bad_json_duplicate_keys_wrong_size_or_missing_coverage(self):
        for raw in (
            b"",
            b"bad",
            (2**60).to_bytes(8, "little"),
            pack(b'{"x":{"dtype":"F32","dtype":"F32","shape":[1],"data_offsets":[0,4]}}'),
            pack(
                b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
            ),
            pack({}),
            pack(dict(x=tensor(), __metadata__={"k": False})),
            pack(dict(x=tensor(dtype="unknown"))),
            pack(dict(x=tensor(shape=[True]))),
            pack(dict(x=tensor(shape=[-1]))),
            pack(dict(x=tensor(shape=[2**100]))),
            pack(dict(x=tensor(start=False))),
            pack(dict(x=tensor(end=5))),
            pack(dict(x=tensor(start=1, end=5)), b"abcde"),
            pack(dict(x=tensor(), y=tensor(5, 9)), b"abcdefghi"),
            pack(dict(x=tensor()), b"abcde"),
            pack(dict(x=tensor()), b"abc"),
        ):
            with self.subTest(raw=raw[:90]):
                self.one.write_bytes(raw)
                self.reject()

    def test_empty_tensor_cannot_match_dense_state_capture(self):
        self.one.write_bytes(pack(dict(x=tensor(), empty=tensor(4, 4, shape=[0, 5]))))
        result = files.inspect_weights(self.root)
        self.assertIsNone(result["weights_sha256"])
        self.assertTrue(result["weights_unmatched"])

    def test_reject_incomplete_index_unindexed_or_duplicate_shards(self):
        self.reject()
        self.one.write_bytes(pack(dict(x=tensor())))
        self.index.write_bytes(b'{"weight_map":{"x":"model.safetensors","x":"model.safetensors"}}')
        self.reject()
        for alias in (
            "../outside.safetensors",
            "..\\other.safetensors",
            "C:/tmp/file.safetensors",
            self.two.name,
        ):
            self.mapping({"x": alias})
            self.reject()
        for names, n in (
            ({}, 4),
            ({"x": self.one.name}, 5),
            ({"y": self.one.name}, 4),
            ({"x": self.one.name, "y": self.one.name}, 4),
        ):
            self.mapping(names, n)
            self.reject()
        self.mapping({"x": self.one.name})
        self.two.write_bytes(pack(dict(y=tensor())))
        self.reject()
        self.mapping(dict(x=self.two.name, y=self.one.name), 8)
        self.reject()
        self.mapping(dict(x=self.one.name, y=self.two.name), 8)
        self.two.write_bytes(pack(dict(x=tensor(), y=tensor(4, 8)), b"abcdefgh"))
        self.reject()
        self.index.unlink()
        self.reject()

    def test_external_links_are_rejected_before_open(self):
        # Portable lstat fixtures, including when a sandbox prohibits creating real links.
        self.one.write_bytes(pack(dict(x=tensor())))
        original = Path.lstat
        for mode, links, flags in (
            (stat.S_IFLNK, 1, 0),
            (stat.S_IFREG, 2, 0),
            (stat.S_IFREG, 1, 0x400),
            (stat.S_IFIFO, 1, 0),
        ):

            def restricted(path):
                if path == self.one:
                    return SimpleNamespace(st_mode=mode, st_nlink=links, st_file_attributes=flags)
                return original(path)

            with (
                self.subTest(mode=mode, links=links, flags=flags),
                patch.object(Path, "lstat", restricted),
                patch.object(os, "open", side_effect=AssertionError("opened link")),
            ):
                self.reject()

    def test_missing_numbered_shards_even_with_matching_partial_index(self):
        partial = self.root / "model-00001-of-00002.safetensors"
        partial.write_bytes(pack(dict(x=tensor())))
        self.reject()
        self.mapping({"x": partial.name})
        self.reject()

    def test_replacement_during_inspection_is_detected(self):
        self.one.write_bytes(pack(dict(x=tensor())))
        read = files._read_shard

        def late_change(*args):
            result = read(*args)
            self.one.write_bytes(b"changed")
            return result

        with (
            patch.object(files, "_read_shard", late_change),
            self.assertRaisesRegex(ValueError, "changed during inspection"),
        ):
            files.inspect_weights(self.root)


if __name__ == "__main__":
    unittest.main()
