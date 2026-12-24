import unittest
from roll187 import STAGES,interval,match_packets,packet_hash,metrics,prefix,summarize


class Progress(unittest.TestCase):
    def test_population(self):
        c=0
        packets=0
        for i in STAGES:
            a,b=interval(i)
            self.assertEqual(a,c)
            self.assertEqual(a%32,0)
            packets+=(b-a+31)//32
            c=b
        self.assertEqual((c,packets),(14042,439))
        self.assertEqual(interval(122),(13952,14042))

    def test_no_holes_or_duplicates(self):
        self.assertEqual(prefix([14,13,17]),(13,14,17))
        for bad in ([13,17],[13,13,14],[14],[13,14,17,19]):
            with self.assertRaises(ValueError):
                prefix(bad)

    def test_capacity_and_hash(self):
        b=[dict(prompt=[[i]]*n) for i,n in enumerate([32,32,26])]
        keys=list(map(packet_hash,b))
        match_packets(b,keys,90)
        for bodies,hashes,n in [(b,keys,96),(b[::-1],keys,90),(b[:2],keys[:2],90),
                               (b,keys[:2],90),(b,[keys[1],keys[0],keys[2]],90)]:
            with self.assertRaises(ValueError):
                match_packets(bodies,hashes,n)

    def test_no_cross_build_score(self):
        base=dict(profile=32,version="0.1")
        for diff in [dict(profile=64),dict(version="0.2.0")]:
            with self.assertRaises(ValueError):
                summarize([base,dict(base,**diff)])

    def test_positive_and_negative(self):
        self.assertIsNone(metrics(0,0,90,[])["relative_loss_pct"])
        self.assertEqual(metrics(3,4,10,[1])["lost"],[1])
        self.assertEqual(metrics(2,1,10,[1])["relative_loss_pct"],50.)
        with self.assertRaises(ValueError):
            metrics(3,0,90,[1])

    def test_unparsed_still_counts(self):
        def stats(score):
            return dict(accepted=0,length=1,conflict=0,frozen_correct=0,final_correct=score)
        p=dict(profile=64,version="0.2.0",count=2,different_ids=[22,23],frozen_lost=[],
               native=stats(1),candidate=stats(1),index=20,receipt="pin",
               groups=dict(changed_both_first_missing=2),
               diagnostic_ordinals=dict(correct_to_length=[22],unparsed_to_correct=[23]))
        result=summarize([p])
        self.assertEqual(result["changed_both_first_missing"],2)
        self.assertEqual(result["diagnostic"]["lost"],[22])
        self.assertEqual(result["frozen"]["lost"],[])
