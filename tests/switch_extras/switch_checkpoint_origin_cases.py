"""Use real tiny safetensors inventories and byte-pinned local listing fixtures."""

from copy import deepcopy
from hashlib import sha256
import json
import sys
import unittest
from unittest.mock import patch

import switch_checkpoint_cases as tiny

with patch.object(sys, "path", [str(tiny.ROOT / "scripts"), *sys.path]):
    import switch_checkpoint as checkpoint
    import switch_checkpoint_origin as origin


def _row(name, data=b"x"):
    return dict(
        Path=name,
        Name=name,
        Sha256=sha256(data).hexdigest(),
        Revision=sha256(name.encode()).hexdigest()[:40],
        Size=len(data),
        Type="blob",
    )


def _raw(rows):
    return json.dumps(dict(Code=200, Success=True, Data=dict(Files=rows))).encode()


class Compare(unittest.TestCase):
    def setUp(self):
        fixture = tiny.CheckpointTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.root = fixture.src
        (self.root / "chat_template.jinja").write_bytes(b"{{ content }}")
        tiny.write(self.root / "preprocessor_config.json", {})
        self.rows = {p.name: _row(p.name, p.read_bytes()) for p in self.root.iterdir()}
        self.info = checkpoint.inventory(self.root)

    def compare(self, *, rows=None, info=None):
        raw = _raw(list(self.rows.values()) if rows is None else rows)
        return origin.compare(
            self.info if info is None else info, raw, expected_sha256=sha256(raw).hexdigest()
        )

    def test_different_file_revisions_and_untracked_sidecars_do_not_attest_a_release(self):
        self.rows.update({n: _row(n) for n in ("configuration.json", "README.md")})
        before = deepcopy(self.info)
        with patch.object(checkpoint, "inventory", side_effect=AssertionError("rescan")):
            result = self.compare()
        self.assertEqual(self.info, before)
        self.assertEqual(result["status"], "match")
        self.assertTrue(result["shards_match"])
        self.assertEqual(result["matched_files"], len(self.rows) - 2)
        self.assertEqual(result["manifest_sha256"], tiny.digest(self.info))
        for key in ("release_identity_verified", "device_requested", "deployment_permitted"):
            self.assertIs(result[key], False)

    def test_intact_shards_cannot_hide_a_template_and_tokenizer_revision_mismatch(self):
        for name in ("chat_template.jinja", "tokenizer_config.json"):
            self.rows[name] = _row(name, b"changed")
        result = self.compare()
        self.assertEqual(result["status"], "mismatch")
        self.assertTrue(result["shards_match"])
        self.assertEqual(result["changed"], ["chat_template.jinja", "tokenizer_config.json"])
        self.assertEqual(result["checked_files"] - result["matched_files"], 2)

    def test_index_metadata_and_sidecars_in_both_directions(self):
        for name in ("config.json", origin.INDEX):
            self.rows[name] = _row(name, b"different")
        del self.rows["preprocessor_config.json"]
        for name in ("spiece.model", "vocab.json"):
            self.rows[name] = _row(name)
        result = self.compare()
        self.assertEqual(result["status"], "mismatch")
        self.assertEqual(result["missing_local"], ["spiece.model", "vocab.json"])
        self.assertEqual(result["extra_local"], ["preprocessor_config.json"])
        self.assertEqual(result["changed"], ["config.json", origin.INDEX])

    def test_standalone_has_no_physical_index(self):
        (self.root / origin.INDEX).unlink()
        info = checkpoint.inventory(self.root)
        self.assertEqual(self.compare(info=info)["missing_local"], [origin.INDEX])
        del self.rows[origin.INDEX]
        self.assertEqual(self.compare(info=info)["status"], "match")
        self.assertEqual(self.compare()["extra_local"], [origin.INDEX])

    def test_full_sorted_shard_map_includes_names_hashes_and_count(self):
        shard = self.rows.pop("model.safetensors")
        for suffix in (
            [],
            [_row("model.safetensors")],
            [dict(shard, Name="other.safetensors", Path="other.safetensors")],
            [shard, _row("other.safetensors")],
        ):
            result = self.compare(rows=[*self.rows.values(), *suffix])
            self.assertEqual(result["status"], "mismatch")
            self.assertFalse(result["shards_match"])
            self.assertEqual(result["changed"], [])

    def test_incomplete_or_ambiguous_raw_listing_rejected(self):
        data = _raw(list(self.rows.values()))
        with self.assertRaisesRegex(ValueError, "listing bytes"):
            origin.compare(self.info, data + b" ", expected_sha256=sha256(data).hexdigest())
        for raw in (
            data.replace(b'"Code": 200', b'"Code": 200, "Code": 200'),
            data.replace(b'"Success": true', b'"Success": false'),
            data.replace(b'"Code": 200', b'"Code": 300'),
            b"[]",
            _raw([]),
        ):
            with self.assertRaises(ValueError):
                origin.compare(self.info, raw, expected_sha256=sha256(raw).hexdigest())
        for row in (
            _row("CONFIG.json"),
            _row("config.json"),
            _row("../config.json"),
            _row("NUL.json"),
            dict(_row("a"), Path="b"),
            dict(_row("a"), Size=True),
            dict(_row("a"), Sha256="0" * 64),
            dict(_row("a"), Revision="latest"),
            dict(_row("a"), Type="tree"),
        ):
            with self.assertRaises(ValueError):
                self.compare(rows=[*self.rows.values(), row])

    def test_malformed_inventory_cannot_disable_file_comparison(self):
        for key in ("config_sha256", "index_sha256", "shards_sha256", "shards", "tokenizer_files"):
            partial = dict(self.info)
            del partial[key]
            with self.assertRaisesRegex(ValueError, "inventory"):
                self.compare(info=partial)
