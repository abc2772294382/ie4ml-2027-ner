"""8B dimensions and the same Q/V adaptation, with the shared word classifier API."""
import torch
from torch import nn
from transformers import Qwen3Model
from token_ner.tags import C
from qwen_ner.model import Recognizer as Original, LowRank


class Recognizer(Original):
    def __init__(self, base, attention):
        nn.Module.__init__(self)
        encoder,info = Qwen3Model.from_pretrained(
            str(base),local_files_only=True,weights_only=True,use_safetensors=True,
            dtype=torch.bfloat16,attn_implementation=attention,output_loading_info=True)
        assert not any(info.get(k) for k in ("missing_keys","mismatched_keys","error_msgs")),info
        assert set(info["unexpected_keys"]) <= {"lm_head.weight"},info
        encoder.requires_grad_(False)
        encoder.config.use_cache = False
        assert len(encoder.layers)==36 and encoder.config.hidden_size==4096
        assert all(p.dtype==torch.bfloat16 for p in encoder.parameters())
        self.encoder = encoder
        for layer in encoder.layers:
            attn = layer.self_attn
            assert attn.is_causal
            attn.q_proj = LowRank(attn.q_proj)
            attn.v_proj = LowRank(attn.v_proj)
        self.head = nn.Sequential(nn.Dropout(.1),nn.Linear(8192,512),nn.GELU(),
                                  nn.LayerNorm(512),nn.Dropout(.1),nn.Linear(512,C*5))
        # A weak initial preference for O. Applied to every label and both lanes.
        with torch.no_grad():
            self.head[-1].bias.view(-1,5)[:,0].fill_(1.)
        params=self.check_trainable()
        assert params["frozen"]==7568405504 and params["adapter"]==3833856
        assert params["trainable"]==8080996
