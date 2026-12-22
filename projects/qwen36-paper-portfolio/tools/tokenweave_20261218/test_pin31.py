import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import torch
import open28
import q32free27
import pin31 as p


class Inputs(unittest.TestCase):
    def test_render(self):
        for model in (q32free27,open28):
            site=ModuleType("mock_site")
            body=p.render(model.render("1"*64))
            self.assertEqual(body.count(b"result=op(**used)"),1)
            self.assertNotIn(b"wait_event(",body[len(p.stream.render(model.render("1"*64))):])
            exec(body,site.__dict__)
            self.assertTrue(callable(site._reuse31))

    def test_reuse(self):
        site=ModuleType("mock_site")
        exec(p.render(open28.render("1"*64)),site.__dict__)
        state={}
        with patch.object(torch,"npu",SimpleNamespace(current_stream=lambda:5),create=True), torch.inference_mode():
            kwargs=dict(query=torch.zeros(25,6,256,dtype=torch.bfloat16),
                        atten_mask=torch.ones(2048,2048,dtype=torch.int8),
                        key=torch.zeros(1),value=torch.zeros(1),block_table=torch.arange(260))
            used,a=site._reuse31(torch,state,kwargs,3)
            kwargs["query"].fill_(1)
            current,b=site._reuse31(torch,state,kwargs,7)
            self.assertIs(used["query"],current["query"])
            self.assertIs(current["key"],kwargs["key"])
            self.assertTrue(torch.equal(current["query"],kwargs["query"]))
            self.assertEqual(b["query"]["actual"],a["query"]["actual"]+1)
            self.assertEqual(b["atten_mask"],a["atten_mask"])
            kwargs["atten_mask"].zero_()
            with self.assertRaises(Exception):
                site._reuse31(torch,state,kwargs,11)


if __name__=="__main__":
    unittest.main()
