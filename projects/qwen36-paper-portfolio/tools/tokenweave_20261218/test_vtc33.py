"""CPU contract for two complete QKV/Z fields and writable GDN inputs."""
import operator
import unittest
from unittest.mock import patch

import torch

import vtc33 as v


class Move(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        # 12 zones, 1 row from each equal piece plus 1 or 2 tail rows.
        cls.n = 42
        cls.spans = []
        order = [[],[],[]]
        tail = 0
        for j in range(12):
            start = (cls.n*j+11)//12
            count = (cls.n*(j+1)+11)//12-start-2
            cls.spans.extend(((0,j,1),(1,j,1),(2,tail,count)))
            tail += count
            order[0].append(start)
            order[1].append(start+1)
            order[2].extend(range(start+2,start+2+count))
        cls.gold = torch.randn(cls.n,4096,generator=torch.Generator().manual_seed(33)).bfloat16()
        cls.parts = tuple(cls.gold[x] for x in order)
        cls.ids = tuple(torch.tensor(x) for x in v.geometry([2,2,38],[2]))

    def test_real_staging_abi(self):
        for q,pre in (([2,2,38],[2]),([32,6,2,2],[0,1])):
            ids = tuple(torch.tensor(x) for x in v.geometry(q,pre))
            v.check_inputs(self.parts,self.spans,ids)
            before = [x.clone() for x in self.parts]
            for mode in (False,True):
                row = v.probe(self.parts,self.spans,ids,self.gold,mode)
                self.assertTrue(row["exact"])
                self.assertEqual(row["flat_aliases_z"],mode)
                self.assertEqual(row["z3_stride"],[1536 if mode else 4096,128,1])
                self.assertEqual(row["flat_stride"],[128,1])
                self.assertFalse(any(v.compare(self.parts,before)))

    def test_cat_count(self):
        for direct in (False,True):
            with patch.object(torch,"cat",wraps=torch.cat) as cat:
                pair = v.fields(self.parts,self.spans,direct)
            self.assertEqual(cat.call_count,1+direct)
            for args in cat.call_args_list:
                self.assertEqual(len(args.args[0]),36)
            self.assertEqual(v.isolated(*pair),direct)

    def test_reject_alias(self):
        old = v.consumers
        def wrong(q,z,ids):
            _,other,flat = old(q,z,ids)
            return q[:4],other,flat
        with patch.object(v,"consumers",wrong), self.assertRaisesRegex(RuntimeError,"alias"):
            v.probe(self.parts,self.spans,self.ids,self.gold,True)

    def test_bad_rows_and_sign_bit(self):
        for q,pre in (([2,38,2],[1]),([1,41],[1]),([2,40],[1,1]),([42],[])):
            with self.assertRaises(RuntimeError):
                v.geometry(q,pre)
        with self.assertRaisesRegex(RuntimeError,"coverage"):
            v.check_inputs(self.parts,self.spans[:-1],self.ids)
        with self.assertRaisesRegex(RuntimeError,"span"):
            v.check_inputs(self.parts,[(0,1,1),*self.spans[1:]],self.ids)
        with self.assertRaisesRegex(RuntimeError,"metadata"):
            v.check_inputs(self.parts,self.spans,[self.ids[0],self.ids[1]-1])
        corrupted = self.gold.clone()
        corrupted.view(torch.int16)[6,4095]^=1
        self.assertFalse(v.probe(self.parts,self.spans,self.ids,corrupted,True)["exact"])
        self.assertEqual(v.compare((torch.tensor([-0.],dtype=v.BF),),
                                   (torch.tensor([0.],dtype=v.BF),)),[1])

    def test_private_fx_consumer_contract(self):
        # This small local FX graph demonstrates the unique split rewrite.
        # It does not assert that a live worker has this particular graph.
        spans = self.spans
        def logical(a,b,c,hidden,weight):
            wide = torch.cat([(a,b,c)[i].narrow(0,start,count) for i,start,count in spans],dim=0)
            n = wide.size(0)
            qkv,z = wide.split([2560,1536],dim=-1)
            z = z.reshape(n,-1,128)
            ba = torch.nn.functional.linear(hidden,weight)
            return qkv,ba,z.reshape(-1,128)
        graph = torch.fx.symbolic_trace(logical)
        norm = torch.randn(self.n,5120).bfloat16()
        weight = torch.randn(24,5120).bfloat16()
        ref = graph(*self.parts,norm,weight)
        node, = [n for n in graph.graph.nodes if n.target is torch.cat]
        split, = [n for n in node.users if n.target=="split"]
        size, = [n for n in node.users if n.target=="size"]
        self.assertEqual(set(node.users),{split,size})
        self.assertEqual(list(split.args[1]),[2560,1536])
        self.assertEqual(split.kwargs["dim"],-1)
        self.assertEqual(set(n.args[1] for n in split.users if n.target==operator.getitem),{0,1})
        inputs = [n for n in graph.graph.nodes if n.op=="placeholder"][:3]
        with graph.graph.inserting_before(node):
            fields = graph.graph.call_function(v.fields,args=(tuple(inputs),tuple(spans),True))
            qkv = graph.graph.call_function(operator.getitem,args=(fields,0))
        size.replace_input_with(node,qkv)
        split.replace_all_uses_with(fields)
        graph.graph.eliminate_dead_code()
        graph.graph.lint()
        graph.recompile()
        got = graph(*self.parts,norm,weight)
        self.assertFalse(any(v.compare(got,ref)))
        self.assertEqual(got[0].shape,(self.n,2560))
        self.assertEqual(got[1].shape,(self.n,24))
        self.assertEqual(got[2].shape,(self.n*12,128))
        self.assertTrue(all(x.is_contiguous() for x in got))


if __name__=="__main__":
    unittest.main()
