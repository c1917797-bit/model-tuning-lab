"""Protocol tests with local fixtures. Nothing connects to a server."""
from pathlib import Path
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json
import time

import plan160 as p
import stage160 as stage
import weights160 as weights
import client160 as c


def command():
    argv=("python vllm serve model --host 127.0.0.1 --port 11 --served-model-name qwen38-27b "
          "--dtype bfloat16 --tensor-parallel-size 4 --seed 0 --max-model-len 33280 "
          "--max-num-batched-tokens 8064 --max-num-seqs 32 --gpu-memory-utilization 0.94 "
          "--no-async-scheduling --enable-chunked-prefill --enable-prefix-caching "
          "--mamba-cache-mode align --enable-prompt-tokens-details --enable-logging-iteration-details "
          "--mamba-ssm-cache-dtype float32 --kv-cache-dtype auto --language-model-only").split()
    graph=dict(mode=3,cudagraph_mode="FULL_DECODE_ONLY",
               cudagraph_capture_sizes=[2,4,8,16,24,32,48,64],pass_config=dict(enable_sp=False))
    return argv+["--speculative-config",json.dumps(dict(method="qwen3_5_mtp",num_speculative_tokens=1)),
                 "--compilation-config",json.dumps(graph)]


class Bindings(TestCase):
    def test_graph(self):
        argv=command()
        self.assertFalse(p.profile(argv,32)["enforce_eager"])
        for bad in (argv+["--enforce-eager"],argv+["--port","12"],
                    argv[:-1]+[argv[-1].replace("FULL_DECODE_ONLY","NONE")],
                    [x for x in argv if x!="--enable-prefix-caching"]):
            with self.assertRaises(ValueError):
                p.profile(bad,32)
        with self.assertRaises(ValueError):
            p.profile(argv,64)

    def test_no_extra_plugins(self):
        env={"VLLM_PLUGINS":"ascend"}
        with TemporaryDirectory() as out:
            root=Path(out)/"native"
            root.mkdir()
            for other in ({"PYTHONPATH":"site"},{"VLLM_PLUGINS":"ascend,q38_weave"}):
                with self.assertRaises(ValueError):
                    stage.verify_stage(NS(env=env),root,"A",dict(env,**other))
            (root/"site").mkdir()
            with self.assertRaises(ValueError):
                stage.verify_stage(NS(env=env),root,"A",env)

    def test_round_identity(self):
        t=NS(k=32,h=NS(BASE="base"),package=Path("fixture"),
             old=dict(plugin_hashes={k:"p" for k in p.score.release.MODULES}),
             wire=NS(ref3=lambda _:dict(sha256=p.score.WHEELS[32])))
        slots=[p.slot(t,"same",i,a) for i in (1,2,3) for a in "AB"]
        p.validate(t,slots,"same")
        for bad in (slots[:2]*3,slots[:-1],slots[::-1]):
            with self.assertRaises(ValueError):
                p.validate(t,bad,"same")
        slots[-1]["plugin_env"]["Q38_WEAVE_MODE"]="verify"
        with self.assertRaises(ValueError):
            p.validate(t,slots,"same")

    def test_manifest_count_and_change(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            data=b"one"
            path=root/"model-weights.sha256"
            for i in range(1,19):
                (root/f"model-{i:05d}-of-00018.safetensors").write_bytes(data)
            path.write_text("".join(p.sha256(data).hexdigest()+"  "+f.name+"\n"
                                  for f in root.glob("*.safetensors")))
            with patch.object(weights,"PIN",p.digest(path)):
                info=weights.audit(root,path,True)
                self.assertEqual(info["bytes"],54)
                (root/"model-00003-of-00018.safetensors").write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    weights.audit(root,path,True)
                (root/"other.safetensors").touch()
                with self.assertRaises(ValueError):
                    weights.audit(root,path,False)

    def test_missing_qualification(self):
        with TemporaryDirectory() as tmp,patch.object(c,"bound",return_value={}):
            with self.assertRaises(ValueError):
                c.qualification(NS(),Path(tmp),Path(tmp)/"absent","bad")


class Metrics:
    def __init__(self,*args):pass
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def start(self):pass
    def finish(self):pass
    def sample(self,*args):pass


class Barrier(TestCase):
    def simulate(self,k,fail=False):
        seen=[]
        def one(base,key,alias,prompt,out,deadline,barrier):
            if key<2:
                self.assertIsNone(barrier)
            else:
                self.assertEqual(barrier.parties,33)
                barrier.wait(timeout=3)
            seen.append(key)
            return dict(ok=not fail or key!=4,key=key,submit=time.monotonic_ns())
        t=NS(wire=NS(Metrics=Metrics,request_case=one,Deadline=lambda *a:NS(remaining=lambda:3)),
             k=k,cap=NS(watch=lambda *a:None),h=NS(KEYS=range(34),ALIAS="unused"),prompts=range(34))
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/"native"
            root.mkdir()
            args=(t,root,10000,0,{"round":2,"common":"fixture"},"test")
            if fail:
                with self.assertRaises(ValueError):
                    c.collect(*args)
            else:
                c.collect(*args)
            result=p.read(root/"client/CLIENT_RESULT.json")
            self.assertEqual(seen[:2],[0,1])
            self.assertEqual(sorted(seen),list(range(34)))
            self.assertEqual(result["round_id"],2)
            self.assertTrue(all(x["submit"]>=result["release_ns"] for x in result["measured"]))
            self.assertEqual(bool(result["error"]),fail)
            with self.assertRaises(FileExistsError):
                c.collect(*args)

    def test_q32(self):
        self.simulate(32)

    def test_q64(self):
        self.simulate(64)

    def test_failure_retained(self):
        self.simulate(32,True)


class Extra(TestCase):
    def test_keep_both_scores_and_each_loss(self):
        import extra160 as extra
        def case(value):
            return dict(frozen=None,last_line_diagnostic=value,ids=str(value))
        rows=[(1483,case(True),case(False)),(1484,case(False),case(True))]
        stats=extra.aggregate(rows)
        self.assertEqual(stats["frozen"]["missing"],[2,2])
        self.assertIsNone(stats["frozen"]["relative_loss_pct"])
        self.assertEqual(stats["last_line_diagnostic"]["right_to_wrong"],[1483])
        self.assertEqual(stats["last_line_diagnostic"]["wrong_to_right"],[1484])
        self.assertEqual(stats["different"],[1483,1484])
        with self.assertRaises(ValueError):
            extra.aggregate(rows[::-1])
