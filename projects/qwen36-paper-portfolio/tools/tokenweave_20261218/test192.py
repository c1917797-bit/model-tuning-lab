"""Feed every S191/S192 admission group through the same gate with partial arrival."""
from types import SimpleNamespace
import unittest
import os

import gate191 as gate


class PacketRelease(unittest.TestCase):
    def test_partial_arrival_across_packets(self):
        for sizes in ([26,26,26,9], [26,9,26,15]):
            with self.subTest(sizes=sizes):
                steps=[]
                pending=[]
                delivered=[]
                notes=[]

                class Core:
                    def is_running(self):
                        return True

                    def _handle_client_request(self,kind,value):
                        delivered.append((kind,value))

                    def _process_input_queue(self):
                        while pending:
                            self._handle_client_request(*pending.pop(0))

                packets=[]
                for packet,width in enumerate(sizes):
                    prompts=[[32*packet+i] for i in range(32)]
                    parts=[(1,1,0,0),(width,width,1,2),(31-width,31-width,width+1,2*(width+1))]
                    steps.append(gate.groups(prompts,parts))
                    packets.append([("add",(SimpleNamespace(prompt_token_ids=p),0)) for p in prompts])
                steps.append([[gate.stamp([0])]])
                gate.attach(Core,"add",steps,notes.append)
                core=Core()
                for packet,items in enumerate(packets):
                    for request in items[:-1]:
                        pending.append(request)
                        core._process_input_queue()
                        self.assertEqual(delivered,[])
                    pending.append(items[-1])
                    for j,n in enumerate([1,sizes[packet],31-sizes[packet]]):
                        core._process_input_queue()
                        self.assertEqual(len(delivered),n)
                        self.assertEqual(notes[-1],dict(packet=packet,step=j,n=n,pid=os.getpid()))
                        for req in delivered:
                            self.assertIs(req[1],items.pop(0)[1])
                        delivered.clear()
                    self.assertFalse(items)
                pending.append(("add",(SimpleNamespace(prompt_token_ids=[0]),0)))
                core._process_input_queue()
                self.assertEqual([x["n"] for x in notes[-1:]],[1])
                self.assertEqual(len(notes),13)
