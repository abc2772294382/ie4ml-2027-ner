"""Qwen3-4B-Base. Retain the two-stage projection initialization before replacing the tagging head."""
import hashlib,random
from head import Actions
import math

import torch
from torch import nn
from torch.nn import functional as F
C=20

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
        from transformers import Qwen3Model
        encoder,info = Qwen3Model.from_pretrained(
            str(base),local_files_only=True,weights_only=True,use_safetensors=True,
            dtype=torch.bfloat16,attn_implementation=attention,output_loading_info=True)
        assert not any(info.get(k) for k in ("missing_keys","mismatched_keys","error_msgs","conversion_errors")),info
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


EXTRA_SEED=450708
EXTRA=(('self_attn','k_proj'),('self_attn','o_proj'),('mlp','gate_proj'),('mlp','up_proj'),('mlp','down_proj'))
TARGETS=['q_proj','v_proj']+[item[1] for item in EXTRA]
def digest(params):
    h=hashlib.sha256()
    for n,p in sorted(params.items()):
        h.update(n.encode()+b'\0')
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def insert(layers):
    # Only CPU generator state is changed inside the block. The original q/v and
    # classifier already exist. The CUDA dropout generator is never reseeded.
    before=torch.get_rng_state()
    gpu=torch.cuda.get_rng_state() if next(layers.parameters()).is_cuda else None
    rng=random.getstate()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(EXTRA_SEED)
        for layer in layers:
            for parent,key in EXTRA:
                module=getattr(layer,parent)
                old=getattr(module,key)
                assert isinstance(old,torch.nn.Linear) and not old.weight.requires_grad
                new=LowRank(old)
                assert not new.b.detach().any() and new.a.detach().abs().sum()>0
                setattr(module,key,new.to(device=old.weight.device))
    assert torch.equal(before,torch.get_rng_state()) and (gpu is None or torch.equal(gpu,torch.cuda.get_rng_state()))
    assert rng==random.getstate()

class Expanded(Recognizer):
    def extend(self):
        assert not getattr(self,'expanded',False)
        old={n:p for n,p in self.named_parameters() if p.requires_grad}
        self.base_hash=digest(old)
        assert len(old)==150
        insert(self.encoder.layers)
        self.expanded=True
        current={n:p for n,p in self.named_parameters() if p.requires_grad}
        assert all(current[n] is p for n,p in old.items())
        assert digest({n:current[n] for n in old})==self.base_hash
        self.extra_hash=digest({n:p for n,p in current.items() if n not in old})
        self.check_trainable()

    def check_trainable(self):
        if not getattr(self,'expanded',False):return super().check_trainable()
        expected={f'encoder.layers.{i}.{m}.{k}.{a}' for i in range(36)
                  for m,k in EXTRA+(('self_attn','q_proj'),('self_attn','v_proj')) for a in 'ab'}
        trainable={n:p for n,p in self.named_parameters() if p.requires_grad}
        assert trainable.keys()==expected|{'head.'+n for n,_ in self.head.named_parameters()}
        assert len(trainable)==510 and all(p.dtype==torch.float32 for p in trainable.values())
        total=sum(p.numel() for p in trainable.values())
        adapter=sum(trainable[n].numel() for n in expected)
        assert total==19189348 and adapter==16515072
        return dict(trainable=total,adapter=adapter,learned_tensors=sorted(trainable),
                    frozen=sum(p.numel() for p in self.parameters() if not p.requires_grad))

class PointerModel(Expanded):
    def features(self,ids,first,last):
        h=self.encoder(input_ids=ids,use_cache=False).last_hidden_state
        h=h.flatten(0,1)
        return torch.cat((h.index_select(0,first),h.index_select(0,last)),dim=-1).float()
    def forward(self,ids,first,last,cap,actions=None):
        x=self.features(ids,first,last)
        if actions is not None:return self.head.objective(x,cap,actions)
        return self.head.decode(x,cap)
    def switch(self):
        legacy=hashlib.sha256(b''.join(v.numpy().tobytes() for v in self.delta().values())).hexdigest()
        self.extend()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(4518)
            self.head=Actions().to(device=next(self.encoder.parameters()).device)
        pairs=self.delta()
        assert len([n for n in pairs if n.startswith("encoder.")])==504
        assert sum(v.numel() for n,v in pairs.items() if n.startswith("encoder."))==16515072
        assert len(pairs)==504+len(list(self.head.parameters())) and all(v.dtype==torch.float32 for v in pairs.values())
        return dict(legacy_initial=legacy,original=self.base_hash,extra=self.extra_hash,all_sha256=digest(pairs),n=len(pairs),
                    trainable=sum(v.numel() for v in pairs.values()),head=digest(dict(self.head.named_parameters())))
