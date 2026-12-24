import unittest
from types import SimpleNamespace
import gate191 as g


class Gate(unittest.TestCase):
    def test_delivery(self):
        class Core:
            def is_running(self):
                return True
            def _handle_client_request(self,k,m):
                received.append((k,m))
            def _process_input_queue(self):
                for req in pending:
                    self._handle_client_request('add',req)
                pending.clear()
        received=[]
        emitted=[]
        tokens=[[i] for i in range(32)]
        plan=g.groups(tokens,[(1,1,0,0),(9,9,1,2),(22,22,10,20)])
        g.attach(Core,'add',[plan,[[g.stamp([0])]]],emitted.append)
        c=Core()
        adds=[(SimpleNamespace(prompt_token_ids=x),0) for x in tokens]
        pending=adds[:5]
        c._process_input_queue()
        self.assertEqual(received,[])
        c._handle_client_request('utility',1)
        self.assertEqual(received.pop(),('utility',1))
        pending.extend(adds[5:])
        for n in (1,10,32):
            c._process_input_queue()
            self.assertEqual(received,[('add',x) for x in adds[:n]])
        pending.append(adds[0])
        c._process_input_queue()
        self.assertEqual([x['n'] for x in emitted],[1,9,22,1])
        with self.assertRaises(ValueError):
            c._handle_client_request('add',adds[0])
        with self.assertRaises(ValueError):
            Core()._handle_client_request('add',adds[1])

    def test_mismatch(self):
        prompts=[[0]]*32
        for bad in ((9,8,1,2),(9,9,1,1),(8,8,1,2)):
            with self.assertRaises(ValueError):
                g.groups(prompts,[(1,1,0,0),bad,(22,22,10,20)])
