import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import native176 as n


class Control(unittest.TestCase):
    def setUp(self):
        self.keys=list(n.order174.fc.KEYS)
        self.digests=[f"{i:064x}" for i in range(34)]
        self.order=self.keys[2:][::-1]

    def test_profile_source(self):
        from unittest.mock import patch
        with TemporaryDirectory() as d:
            root=Path(d).resolve()
            first=root/n.SOURCES[32][0]
            second=root/n.SOURCES[64][0]
            first.mkdir()
            second.mkdir()
            for p in (first,second):
                (p/"launch.sha256").write_text("wrong")
            with self.assertRaises(ValueError):
                n.release_source(root,64)
            with self.assertRaises(ValueError):
                n.release_source(root,16)
            with patch.object(n,"digest",return_value=n.SOURCES[32][1]):
                self.assertEqual(n.release_source(root,32)[2],"tw174-long32-ozx7grpj")
                with self.assertRaises(ValueError):
                    n.release_source(root,64)
            with patch.object(n,"digest",return_value=n.SOURCES[64][1]):
                self.assertEqual(n.release_source(root,64)[2],"tw174-long64-gvfrpp0e")

    def test_only_prompts(self):
        ordered=n.layout(self.keys,self.digests,self.order)
        self.assertEqual(ordered,self.digests[:2]+self.digests[2:][::-1])
        files=n.package(ordered)
        self.assertEqual(len(files),3)
        self.assertNotIn(b"output_token_ids",files["tw_wave.py"])
        with TemporaryDirectory() as d:
            site=Path(d).resolve()/"site"
            pins=n.install(site,files,True)
            self.assertEqual(pins,n.install(site,files))
            (site/"other.py").touch()
            with self.assertRaises(ValueError):
                n.install(site,files)

    def test_membership(self):
        for errors in (self.keys[:32],self.order[1:],self.order[:31]+self.order[:1]):
            with self.assertRaises(ValueError):
                n.layout(self.keys,self.digests,errors)
        with self.assertRaises(ValueError):
            n.layout(self.keys,self.digests[:-1]+["x"],self.order)

    def test_packet_first_change(self):
        from positions176 import changes, locate
        rows={k:dict(request=k,ids=[5]*512,widths=[1]+[2]*255+[1]) for k in self.keys}
        a=dict(order=self.order,start={k:1 for k in self.order},frames=[[0,0,32,64]]*259,rows=rows)
        k=self.order[0]
        self.assertEqual(locate(a,k,512)["column"],1)
        self.assertEqual(locate(a,k,3)["column"],2)
        b=dict(a,rows=dict(rows))
        b["rows"][k]=dict(rows[k],ids=[5,6]+[5]*510,widths=[1,1]+[2]*255)
        change,=changes(a,b)["changes"]
        self.assertEqual((change["position"],change["first_width_change"]),(2,2))
        self.assertFalse(change["earlier_width_change"])
        self.assertEqual(change["native"]["step"],3)
        b["rows"][k]["ids"]=[5]*140+[6]+[5]*371
        self.assertTrue(changes(a,b)["changes"][0]["earlier_width_change"])
        with self.assertRaises(ValueError):
            locate(a,k,513)

    def test_prior_receipt(self):
        from queue176 import prior_ready
        with TemporaryDirectory() as d:
            root=Path(d)
            tag="tw174-long64-ozx7grpj"
            p=root/(tag+".example")
            p.mkdir()
            self.assertFalse(prior_ready(root,tag))
            with self.assertRaises(ValueError):
                prior_ready(root,"unknown")
            (p/"exit_code").write_text("0")
            self.assertTrue(prior_ready(root,tag))
            (p/"exit_code").write_text("1")
            with self.assertRaises(ValueError):
                prior_ready(root,tag)

    def test_never_promote(self):
        def sample():
            return dict(order=self.order,start={key:i for i,key in enumerate(self.order)},
                        frames=[[1,2,3,4]],rows={key:dict(request=key,ids=[1,2],widths=[1,1])
                                                   for key in self.keys})
        a,b=sample(),sample()
        v=n.outcome(a,b)
        self.assertTrue(v["all_ids_equal"])
        self.assertFalse(any(v[k] for k in ("formal","worker_layout_observed","state_equivalence","free_lossless")))
        b["rows"][self.keys[-1]].update(ids=[1,3],widths=[2])
        b["frames"][0][1]=3
        v=n.outcome(a,b)
        self.assertFalse(v["all_ids_equal"] or v["same_packet_widths"] or v["same_frames"])
        self.assertEqual(v["comparison"]["matched"],31)
        b["rows"][self.keys[0]]["request"]="changed"
        with self.assertRaises(ValueError):
            n.outcome(a,b)


if __name__=="__main__":
    unittest.main()
