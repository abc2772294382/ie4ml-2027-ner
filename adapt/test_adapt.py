"""Small CPU fixtures using synthetic text and random linear projections."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import torch
from torch import nn
from .model import insert,EXTRA
from qwen_ner.model import LowRank
from token_ner.tags import segments
import numpy as np

def block():
    def layer():
        return nn.Linear(16,16,bias=False).requires_grad_(False)
    return SimpleNamespace(self_attn=SimpleNamespace(q_proj=LowRank(layer()),v_proj=LowRank(layer()),
        k_proj=layer(),o_proj=layer()),mlp=SimpleNamespace(gate_proj=layer(),up_proj=layer(),down_proj=layer()))


class TestExtended(TestCase):
    def test_zero_update_and_rng(self):
        torch.manual_seed(13)
        b=block()
        x=torch.randn(4,16)
        q,v=b.self_attn.q_proj,b.self_attn.v_proj
        old=[getattr(getattr(b,m),k)(x) for m,k in EXTRA]
        state=torch.get_rng_state()
        with patch("torch.cuda.get_rng_state",return_value=state):
            insert([b])
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        self.assertIs(b.self_attn.q_proj,q)
        self.assertIs(b.self_attn.v_proj,v)
        for (m,k),expected in zip(EXTRA,old):
            op=getattr(getattr(b,m),k)
            self.assertIsInstance(op,LowRank)
            self.assertTrue(torch.equal(expected,op(x)))
            op(x).square().sum().backward()
            self.assertGreater(op.b.grad.abs().sum().item(),0)
            self.assertEqual(op.a.grad.abs().sum().item(),0)
            self.assertIsNone(op.original.weight.grad)

    def test_tags_and_offsets(self):
        docs=[dict(sentences=[["aa"],[],["bb","cc"]])]
        scores=np.zeros((3,20,5),dtype=np.float32)
        scores[:,:,0]=1
        scores[0,0,4]=scores[0,2,4]=5
        scores[1,0,1]=scores[2,0,3]=5
        scores[1,1,4]=5
        for cost in [0.,.5]:
            g=segments(docs,[scores],cost)[0]
            self.assertEqual(len(g[0]),2)
            self.assertFalse(g[1])
            self.assertEqual({tuple(x[:2]) for x in g[2]},{(1,2),(1,1)})
