"""Extend a fresh 8B recognizer only after all its original parameters exist."""
import hashlib
import random
import torch
from scale8.backbone import Recognizer
from qwen_ner.model import LowRank,RANK,ALPHA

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
    gpu=torch.cuda.get_rng_state()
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
    assert torch.equal(before,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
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
        assert total==26070628 and adapter==21823488
        return dict(trainable=total,adapter=adapter,learned_tensors=sorted(trainable),
                    frozen=sum(p.numel() for p in self.parameters() if not p.requires_grad))
