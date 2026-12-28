import torch
import torch.nn.functional as F
from torch import nn
from transformers import DebertaV2Model

from .tags import C


class TokenModel(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.encoder, info = DebertaV2Model.from_pretrained(
            base,local_files_only=True,weights_only=True,use_safetensors=False,
            attn_implementation="eager",output_loading_info=True)
        assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
        assert all(k.startswith(("lm_predictions.","mask_predictions.")) for k in info["unexpected_keys"])
        h = self.encoder.config.hidden_size
        assert h==1024
        self.head = nn.Sequential(nn.Dropout(.1),nn.Linear(h*2,512),nn.GELU(),
                                  nn.LayerNorm(512),nn.Dropout(.1),nn.Linear(512,C*5))

    def forward(self,ids,mask,first,last):
        z = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state.flatten(0,1)
        features = torch.cat([z.index_select(0,first),z.index_select(0,last)],dim=-1)
        return self.head(features).view(ids.size(0),-1,C,5).float()


def objective(logits, target):
    t = target.flatten()
    ce = F.cross_entropy(logits.float().reshape(-1,5),t,ignore_index=-100,reduction="none")
    weight = torch.where(t==0,.25,1.)
    return (ce*(1-torch.exp(-ce))*weight).sum()/(t!=-100).sum().clamp_min(1)


def test_loss():
    x = torch.zeros(3,5,device="cuda",requires_grad=True)
    y = torch.tensor([0,4,-100],device="cuda")
    z = objective(x,y)
    z.backward()
    g = x.grad.cpu().numpy()
    assert g[0,0]<0 and g[1,4]<0 and not g[2].any() and abs(g[1,4]/g[0,0]-4.)<1.e-5
