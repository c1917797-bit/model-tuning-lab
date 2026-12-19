"""Offline tests for the Q64 equal-capacity diagnostic."""
from unittest import TestCase
from unittest.mock import patch
import test_wave_depth
import capacity_wave as cap
import tw_capacity


class CapacityControl(TestCase):
    def test_capacity(self):
        log = "NPU KV cache size: 710,612 tokens, Maximum concurrency"
        self.assertEqual(cap.capacity(log),710612)
        for text in ("",log+"\nNPU KV cache size: 710621 tokens"):
            with self.assertRaises(ValueError):
                cap.capacity(text)

    def test_control_reserve(self):
        text = f"native-capacity-control {tw_capacity.BYTES}"
        self.assertEqual(cap.reserve(text,"Aobs")["expected_bytes"],cap.audit.RESERVE)
        for log in ("","native-capacity-control 16",text+"\nweave-stream-workspace 123"):
            with self.assertRaises(ValueError):
                cap.reserve(log,"Aobs")

    def test_only_a(self):
        x=test_wave_depth.DepthAudit()
        x.setUp()
        self.addCleanup(x.doCleanups)
        ctx=cap.configure(x.ctx)
        root=x.root/"Aobs"
        root.mkdir()
        plan,files=cap.expected(ctx,root,"Aobs",1)
        env,pins=ctx.mp.stage(ctx.h,root,plan["spec"])
        cap.entry.q64.check_site(root,files)
        self.assertEqual(env,plan["plugin_env"])
        self.assertEqual(pins,plan["plugin_hashes"])
        self.assertNotIn("tw_live.py",pins)
        with self.assertRaises(ValueError):
            cap.expected(ctx,root,"Bobs",1)
        with patch.object(cap,"PIN","0"*64),self.assertRaises(ValueError):
            cap.expected(ctx,root,"Aobs",1)
