"""In-memory checks for the matched HTTP probe, without model or network access."""
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import hypic_multi_probe as probe


class Words:
    def __init__(self):
        self.words = {}

    def encode(self, text):
        return [self.words.setdefault(key,len(self.words)+1)
                for key in re.findall(r"\n|\w+|[^\s\w]",text)]


def fake_reply(rid, n, answer, ids=None, reason="stop"):
    if ids is None:
        ids = [5,7]
    return probe.encode(dict(id=rid, usage=dict(prompt_tokens=n,completion_tokens=len(ids)),
                             choices=[dict(token_ids=ids,text=answer,finish_reason=reason)]))


def receipts(arm):
    files, rows, cases = {}, [], []
    for i,group in enumerate(probe.GROUPS):
        ids = [6,4,i]
        raw = probe.body("m",ids,5)
        stem = f"{i:03d}"
        files[stem+".request"] = raw
        case = dict(index=i,group=group,wave=group,name=group,prompt_tokens=3,max_tokens=5,
                    reference=None if i==0 else "A",expected_mode="native",prefix_tokens=0,
                    prefix_sha=None,request_sha256=probe.sha(raw))
        cases.append(case)
        resp = fake_reply(arm+str(i),3,"A")
        files[stem+".body"] = resp
        rows.append(dict(probe.parse(case,resp),start_ns=10*i,end_ns=10*i+1,status=200))
    files["details.jsonl"] = b"".join(probe.encode(row)+b"\n" for row in rows[::-1])
    files["config.json"] = probe.encode(dict(schema="hypic-multi-probe/v1",model="m",cases=cases))
    files["summary.json"] = probe.encode(probe.summary(rows))
    return {str(Path(arm)/name):val for name,val in files.items()}


class Probe(unittest.TestCase):
    def test_records_and_evictions(self):
        tokenizer = Words()
        cases = list(probe.retrieval(tokenizer.encode))
        self.assertEqual(len(cases),12)
        slots = []
        answers = set()
        for wave,name,ids,answer,mode,size in cases:
            key = name[0]
            options = probe.OPTIONS
            offset = int(name[1:])%4
            word = (options[offset:]+options[:offset])["ABCD".index(answer)]
            answers.add(answer)
            # The signed record occurs wholly before the boundary.
            line = tokenizer.encode("Signed record: The dispatch color is "+word+".\n")
            self.assertEqual(ids[size-len(line):size],line)
            for i in range(size,len(ids)):
                self.assertNotEqual(ids[i:i+len(line)],line)
            digest = probe.prefix_sha(ids[:size])
            self.assertEqual("hot" if digest in slots else "cold",mode)
            if mode=="hot":
                slots.remove(digest)
            else:
                self.assertEqual((len(ids)-2)//128*128,size)
            slots = (slots+[digest])[-2:]
            self.assertEqual(probe.DOCS[key][0],size)
            self.assertGreater(len(ids)-size,1)
        self.assertEqual(answers,set("ABCD"))
        self.assertEqual(len({len(x[2]) for x in cases}),11)
        self.assertLess(sum(len(x[2]) for x in cases),200000)

    def test_strict_answer_and_ids(self):
        case = dict(prompt_tokens=7,max_tokens=2,reference="A")
        response = fake_reply("r1",7," A\n")
        self.assertTrue(probe.parse(case,response)["correct"])
        self.assertFalse(probe.parse(case,fake_reply("r2",7,"A or C"))["correct"])
        self.assertFalse(probe.parse(case,fake_reply("r3",7,"A",reason="length"))["correct"])
        for bad in (fake_reply("r4",8,"A"),fake_reply("r5",7,"A",[]),
                    fake_reply("r6",7,"A",[4],reason="length")):
            with self.assertRaises(ValueError):
                probe.parse(case,bad)

    def test_replay_and_tamper(self):
        files = {**receipts("A"),**receipts("B")}
        with patch.object(Path,"read_bytes",lambda p:files[str(p)]):
            report = probe.score(Path("A"),Path("B"))
            self.assertEqual(report["worker_hits"],"unverified")
            self.assertEqual(report["groups"]["retrieval"]["ids_and_finish_equal"],1)
            with self.assertRaises(ValueError):
                probe.score(Path("A"),Path("A"))
            for key,mutation in (("001.body",fake_reply("A1",3,"B")),
                                 ("002.request",probe.body("m",[6,5,2],5)),
                                 ("details.jsonl",b"")):
                k = str(Path("A")/key)
                with patch.dict(files,{k:mutation}),self.assertRaises(ValueError):
                    probe.score(Path("A"),Path("B"))

    def test_first_difference(self):
        rows = [dict(group=g,name=g,index=i,request_sha256="x",ids=[1,4],finish="stop",
                     prediction="A",correct=True,prompt_tokens=5,completion_tokens=2)
                for i,g in enumerate(probe.GROUPS)]
        other = [dict(x) for x in rows]
        other[-1].update(ids=[1,3],correct=False)
        r = probe.compare(rows,other)["retrieval"]
        self.assertEqual(r["relative_loss_pct"],100)
        self.assertEqual(r["mismatches"][0]["first_difference"],2)

    def test_client_refuses_remote_service(self):
        with self.assertRaises(ValueError):
            probe.run(SimpleNamespace(url="http://example.test:8000"))


if __name__=="__main__":
    unittest.main()
