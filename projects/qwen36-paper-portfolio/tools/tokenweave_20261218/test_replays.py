"""Audit live shape coverage including prompts replayed during generation."""
import json
from pathlib import Path
import tempfile
import unittest

import audit_live as a
from q64_tests import line, trace


class TestReplay(unittest.TestCase):
    def test_exact_engine_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            b=root/"candidate"
            (b/"site").mkdir(parents=True)
            pins={}
            for name in ("tw_live.py","tw_stream.py","tw_capture.py"):
                src=Path(a.__file__).with_name(name)
                (b/"site"/name).write_bytes(src.read_bytes())
                pins[name]=a.digest(src)
            (root/"exit_code").write_text("0")
            (b/"cleanup.json").write_text(json.dumps({"server_exit":0}))
            spec=dict(plugins=[dict(key="q38_weave",env=dict(Q38_WEAVE_MODE="verify"))])
            plan=dict(spec=spec,simultaneous=True,baseline="ppas-q32-A-probe02.zpMY6PPS",plugin_hashes=pins)
            (b/"ENTRY_PLAN.json").write_text(json.dumps(plan))
            events=[(1,7168,1,2)]*68+[(1,512,31,62)]*2+[(0,0,31,62),(0,0,31,7228),
                   (0,0,31,7228),(0,0,31,1851),(0,0,30,7226),(0,0,30,7225)]
            (b/"server.stdout").write_text("\n".join(line(i,*row) for i,row in enumerate(events,523)))
            (b/"server.stderr").write_text("")
            rep=dict(plugins=["q38_weave"],graph_logs_present=True,formal_comparison=False,measured_exact=22)
            trace(b,pins,[7170]*68)
            with self.assertRaisesRegex(ValueError,"coverage"):
                a.inspect(root,rep)
            trace(b,pins,[7170]*68+[7228,7228,7226])
            result=a.inspect(root,rep)
            self.assertEqual(result["boundary_checks"],53676)
            self.assertEqual(len(result["generation_replays"]),3)
            trace(b,pins,[7170]*68+[7228,7226,7228])
            with self.assertRaisesRegex(ValueError,"shape"):
                a.inspect(root,rep)
