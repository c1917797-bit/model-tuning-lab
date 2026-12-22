"""Logical active slots and hash layout for the S41 target observer."""
import unittest
from types import SimpleNamespace as NS
from hashlib import sha256
import cache41_probe as c

try:
    import torch
except ImportError:
    torch=None


class Indices(unittest.TestCase):
    def test_recycled_pages(self):
        rows=[["x",65535,3],["y",0,2]]
        # Only the last two physical pages of x are touched.
        table=[99]*511+[17,4]
        self.assertEqual(c._logical41(rows,[table,[6]],128),
                         [18*128-1,4*128,4*128+1,6*128,6*128+1])
        with self.assertRaises(ValueError):
            c._logical41(rows,[table,[4]],128)
        with self.assertRaises(ValueError):
            c._logical41(rows,[table[:-1],[6]],128)

    def test_spec_slots_keep_order(self):
        rows=[["x",65542,2],["y",101,40],["z",65536,1]]
        flags=[True,False,True]
        seq=c._index41(rows,flags,[[7,4],[12,0]],[11],[2,1])
        self.assertEqual(seq,[[[7,4],2],[[11],0],[[12],1]])
        self.assertEqual(c._runs41([7,4,11,12]),[[7,1],[4,1],[11,2]])
        for bad in ([[7,11],[12,0]],[[7],[12,0]],[[7,0],[12,1]]):
            with self.assertRaises(ValueError):
                c._index41(rows,flags,bad,[11],[2,1])
        with self.assertRaises(ValueError):
            c._index41(rows,flags,[[7,4],[12,0]],[11],[0,1])

    @unittest.skipIf(torch is None,"tensor fixture needs torch")
    def test_shared_backing_must_have_disjoint_active_bytes(self):
        cache=torch.arange(40).view(10,4)
        one=c._ranges41(cache,[(2,2)],(3,"ssm"))
        other=c._ranges41(cache[1:],[(3,1)],(7,"ssm"))
        c._disjoint41(other+one)
        with self.assertRaises(ValueError):
            c._disjoint41(one+c._ranges41(cache[1:],[(2,1)],(7,"ssm")))
        self.assertEqual(c._pages41([894,895,896,1795],896),[(0,894,2),(1,0,1),(2,3,1)])

    @unittest.skipIf(torch is None,"tensor fixture needs torch")
    def test_strided_adjacent_ssm_slots_exclude_shared_conv_bytes(self):
        # A Q64 hybrid page has 229376 FP32 words. The recurrent state begins
        # after the 4 x 2560 BF16 conv rows, leaving a gap between adjacent slots.
        arena=torch.empty(4,229376,dtype=torch.float32)
        ssm=arena[:,5120:5120+196608].view(4,12,128,128)
        conv=arena[:,:5120].view(torch.bfloat16).view(4,4,2560)
        self.assertFalse(ssm.is_contiguous())
        self.assertEqual(ssm.stride(0),229376)
        spans=c._ranges41(ssm,c._runs41([1,2]),(0,"ssm"))
        self.assertEqual(sum(end-start for start,end,_ in spans),2*196608*4)
        adjacent=c._ranges41(conv[2],[(0,4)],(0,"conv"))
        c._disjoint41(spans+adjacent)
        # One FP32 word extending into the second SSM slot must be rejected.
        overlap=c._ranges41(arena[:,5119:5121],[(2,1)],(1,"overlap"))
        with self.assertRaises(ValueError):
            c._disjoint41(spans+overlap)

    @unittest.skipIf(torch is None,"tensor fixture needs torch")
    def test_metadata_padding_and_previous_acceptance(self):
        conv=NS(cache_indices=torch.tensor([11,-1]),query_start_loc=torch.tensor([0,40,40]))
        m=NS(spec_sequence_masks=torch.tensor([1,0,1,1]),num_prefills=1,num_decodes=0,
             spec_state_indices_tensor=torch.tensor([[7,4],[12,0],[0,0]]),
             non_spec_state_indices_tensor=torch.tensor([11,-1]),
             non_spec_query_start_loc=torch.tensor([0,40,40]),
             prefill_query_start_loc=torch.tensor([0,40]),
             non_spec_prefill_metadata=NS(causal_conv1d=conv),
             non_spec_decode_metadata=None,
             prefill_state_indices=torch.tensor([11]))
        spec=NS(cache_indices=m.spec_state_indices_tensor,
                query_start_loc=torch.tensor([0,2,3,3]),num_accepted_tokens=torch.tensor([2,1,0]))
        m.spec_decode_metadata=NS(spec_causal_conv1d=spec)
        rows=[["x",65542,2],["y",101,40],["z",65536,1]]
        self.assertEqual(c._gdn41(m,rows),[[[7,4],2],[[11],0],[[12],1]])
        spec.query_start_loc[1]=1
        with self.assertRaises(ValueError):
            c._gdn41(m,rows)

    @unittest.skipIf(torch is None,"tensor fixture needs torch")
    def test_plain_decode_and_prefill_conv_destinations(self):
        rows=[["x",65539,1],["y",14,5],["z",0,7]]
        conv=NS(cache_indices=torch.tensor([17,6,9,-1]),
                query_start_loc=torch.tensor([0,1,6,13,13]))
        dec=NS(cache_indices=torch.tensor([17]),query_start_loc=torch.tensor([0,1]))
        m=NS(spec_sequence_masks=None,num_decodes=1,num_prefills=2,
             non_spec_state_indices_tensor=torch.tensor([17,6,9,-1]),
             non_spec_query_start_loc=torch.tensor([0,1,6,13,13]),
             prefill_state_indices=torch.tensor([6,9]),
             prefill_query_start_loc=torch.tensor([0,5,12]),
             non_spec_prefill_metadata=NS(causal_conv1d=conv),
             non_spec_decode_metadata=NS(causal_conv1d=dec))
        self.assertEqual(c._gdn41(m,rows),[[[17],0],[[6],0],[[9],0]])
        for field,index in ((dec.cache_indices,0),(dec.query_start_loc,1),
                            (conv.cache_indices,0),(conv.cache_indices,1),(conv.query_start_loc,2),
                            (m.prefill_query_start_loc,1),(m.prefill_state_indices,1)):
            with self.subTest(field=field,index=index):
                field[index]+=1
                with self.assertRaises(ValueError):
                    c._gdn41(m,rows)
                field[index]-=1
        m.num_decodes=0
        with self.assertRaises(ValueError):
            c._gdn41(m,rows)

    @unittest.skipIf(torch is None,"tensor fixture needs torch")
    def test_plain_decode_conv_ignores_padding_only(self):
        rows=[["x",65540,1],["y",65566,1]]
        dec=NS(cache_indices=torch.tensor([7,3,-1]),query_start_loc=torch.tensor([0,1,2,2]))
        m=NS(spec_sequence_masks=None,num_decodes=2,num_prefills=0,
             non_spec_state_indices_tensor=torch.tensor([7,3,-1]),
             non_spec_query_start_loc=torch.tensor([0,1,2,2]),
             prefill_state_indices=None,prefill_query_start_loc=None,
             non_spec_prefill_metadata=None,non_spec_decode_metadata=NS(causal_conv1d=dec))
        self.assertEqual(c._gdn41(m,rows),[[[7],0],[[3],0]])
        dec.cache_indices=dec.cache_indices.view(-1,1)
        self.assertEqual(c._gdn41(m,rows),[[[7],0],[[3],0]])
        dec.cache_indices[1]=5
        with self.assertRaises(ValueError):
            c._gdn41(m,rows)
        dec.cache_indices[1]=3
        dec.query_start_loc[1]=2
        with self.assertRaises(ValueError):
            c._gdn41(m,rows)

    @unittest.skipIf(torch is None,"tensor fixture needs torch")
    def test_kv_cross_check_and_real_byte_order(self):
        rows=[["x",127,2],["y",0,1]]
        m=NS(query_start_loc=torch.tensor([0,2,3,6]),seq_lens=torch.tensor([129,1,3]),
             block_tables=torch.tensor([[2,4],[1,0],[0,0]]),
             slot_mapping=torch.tensor([383,512,128,-1,-1]))
        _,ids=c._kv41(m,rows,128)
        self.assertEqual(ids,[383,512,128])
        m.slot_mapping[1]=0
        with self.assertRaises(ValueError):
            c._kv41(m,rows,128)
        x=torch.tensor([1.,0.,-0.,7.,3.],dtype=torch.bfloat16)
        got=c._span41(torch,x,c._runs41([4,1,2]))
        ref=torch.tensor([3.,0.,-0.],dtype=torch.bfloat16)
        self.assertEqual(c._digest41(got.view(torch.uint8)),
                         sha256(ref.view(torch.uint8).numpy().tobytes()).hexdigest())
        got[2]=0.
        self.assertNotEqual(c._digest41(got.view(torch.uint8)),
                            c._digest41(ref.view(torch.uint8)))


if __name__=="__main__":
    unittest.main()
