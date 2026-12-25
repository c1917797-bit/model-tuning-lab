"""Exercise the input-only controls without loading a deployment."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import unittest

from fifo198 import full,matches


class Fifo(unittest.TestCase):
    def test_capacity(self):
        plan=full([[0]*300 for _ in range(32)],8064)
        self.assertEqual(plan,[(1,300),(26,7800),(5,1500)])
        self.assertTrue(matches({"gap":0,"prefill":[(n,c,0,0) for n,c in plan]},plan))
        self.assertFalse(matches({"gap":1,"prefill":[(n,c,0,0) for n,c in plan]},plan))

    def test_reserve_and_refuse(self):
        self.assertEqual(full([[0]*100 for _ in range(32)],3100),[(1,100),(30,3000),(1,100)])
        self.assertIsNone(full([[0]*550 for _ in range(32)],8064))
        self.assertIsNone(full([[0]]*31,8064))


def need(v,why):
    if not v:
        raise ValueError(why)


def layout(prompts,steps):
    # The entry point imports the frozen yyp job at module scope.
    tree=ast.parse(Path(__file__).with_name("control198.py").read_text(encoding="utf-8"))
    fn,=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=="layout"]
    scope=dict(need=need,json=json,sha256=sha256)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),"control198.py","exec"),scope)
    return scope["layout"](prompts,steps)


class Admission(unittest.TestCase):
    def setUp(self):
        self.p=[[j,j] for j in range(32)]
        self.steps=[(2,4,0,0),(26,52,2,4),(4,8,27,54)]

    def test_retirement(self):
        plan=layout(self.p,self.steps)
        self.assertEqual(list(map(len,plan)),[2,26,4])
        self.assertEqual(len(set(x for group in plan for x in group)),32)

    def test_partial_or_wrong_decode(self):
        for bad in ((4,7,27,54),(4,8,29,58),(4,8,27,55),(3,6,27,54)):
            with self.assertRaises(ValueError):
                layout(self.p,self.steps[:2]+[bad])

    def test_order(self):
        control=layout(self.p,self.steps)
        self.p[0],self.p[1]=self.p[1],self.p[0]
        self.assertNotEqual(control,layout(self.p,self.steps))
