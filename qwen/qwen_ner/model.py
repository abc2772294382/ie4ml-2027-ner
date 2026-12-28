"""Supervised causal classifier. All trainable parameters carry their own FP32 master value."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3Model
from token_ner.tags import C

RANK = 8
ALPHA = 16


class LowRank(nn.Module):
    def __init__(self, layer):
        super().__init__()
        assert not any(p.requires_grad for p in layer.parameters())
        self.original = layer
        self.a = nn.Parameter(torch.empty(RANK,layer.in_features))
        self.b = nn.Parameter(torch.zeros(layer.out_features,RANK))
        nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))

    def forward(self,x):
        h = F.linear(x,self.a.to(x.dtype))
        return self.original(x) + F.linear(h,self.b.to(x.dtype)) * (ALPHA/RANK)


class Recognizer(nn.Module):
    def __init__(self, base, attention):
        super().__init__()
        encoder,info = Qwen3Model.from_pretrained(
            str(base),local_files_only=True,weights_only=True,use_safetensors=True,
            dtype=torch.bfloat16,attn_implementation=attention,output_loading_info=True)
        assert not any(info.get(k) for k in ("missing_keys","mismatched_keys","error_msgs")),info
        assert set(info["unexpected_keys"]) <= {"lm_head.weight"},info
        encoder.requires_grad_(False)
        encoder.config.use_cache = False
        assert len(encoder.layers)==36 and encoder.config.hidden_size==2560
        assert all(p.dtype==torch.bfloat16 for p in encoder.parameters())
        self.encoder = encoder
        for layer in encoder.layers:
            attn = layer.self_attn
            assert attn.is_causal
            attn.q_proj = LowRank(attn.q_proj)
            attn.v_proj = LowRank(attn.v_proj)
        self.head = nn.Sequential(nn.Dropout(.1),nn.Linear(5120,512),nn.GELU(),
                                  nn.LayerNorm(512),nn.Dropout(.1),nn.Linear(512,C*5))
        # A weak initial preference for O. Applied to every label and both lanes.
        with torch.no_grad():
            self.head[-1].bias.view(-1,5)[:,0].fill_(1.)
        self.check_trainable()

    def check_trainable(self):
        expected = {f"encoder.layers.{i}.self_attn.{q}_proj.{p}"
                    for i in range(36) for q in "qv" for p in "ab"}
        actual = {n for n,p in self.named_parameters() if p.requires_grad}
        assert actual == expected | {"head."+n for n,_ in self.head.named_parameters()}
        assert all(p.dtype==torch.float32 for p in self.parameters() if p.requires_grad)
        return dict(trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
                    adapter=sum(p.numel() for p in self.encoder.parameters() if p.requires_grad),
                    frozen=sum(p.numel() for p in self.parameters() if not p.requires_grad),
                    learned_tensors=sorted(actual))

    def delta(self):
        return {n:p.detach().cpu().contiguous() for n,p in self.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def load_delta(self,state):
        dest = {n:p for n,p in self.named_parameters() if p.requires_grad}
        assert dest.keys()==state.keys()
        for n,x in state.items():
            assert dest[n].dtype==x.dtype and dest[n].shape==x.shape and torch.isfinite(x).all()
            dest[n].copy_(x)

    def forward(self,ids,first,last):
        # Strictly causal, right PAD only. No left pads, no packed independent examples.
        # Future PAD can never affect an owned hidden state. Tested with changed suffix IDs.
        z = self.encoder(input_ids=ids,use_cache=False).last_hidden_state.flatten(0,1)
        x = torch.cat((z.index_select(0,first),z.index_select(0,last)),dim=-1).float()
        return self.head(F.layer_norm(x,(x.size(-1),))).view(ids.size(0),-1,C,5)
