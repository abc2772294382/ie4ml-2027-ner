"""Class-specific GlobalPointer with rotary word positions, not subtoken distances."""
import math

import torch
from torch import nn
from transformers import BertModel

from .packing import LABELS


class GlobalPointer(nn.Module):
    def __init__(self, base, dim=64):
        super().__init__()
        self.encoder, info = BertModel.from_pretrained(
            base, add_pooling_layer=False, attn_implementation="eager",
            local_files_only=True, output_loading_info=True, weights_only=True)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError(info)
        self.dim = dim
        self.dropout = nn.Dropout(0.1)
        self.query = nn.Linear(self.encoder.config.hidden_size, len(LABELS)*dim)
        self.key = nn.Linear(self.encoder.config.hidden_size, len(LABELS)*dim)
        phase = torch.arange(512)[:, None] * (10000. ** (-torch.arange(0, dim, 2)/dim))
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)

    def rotate(self, x, batch):
        # Complex multiplication implemented with real operations for accelerators.
        x = x.view(batch, -1, len(LABELS), self.dim).transpose(1, 2).float()
        a, b = x.chunk(2, dim=-1)
        c, s = self.cos[:x.size(2)], self.sin[:x.size(2)]
        return torch.cat((a*c-b*s, a*s+b*c), dim=-1)

    def forward(self, ids, mask, first, last):
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        hidden = self.dropout(hidden.flatten(0, 1))
        q = self.rotate(self.query(hidden.index_select(0, first)), ids.size(0))
        k = self.rotate(self.key(hidden.index_select(0, last)), ids.size(0))
        return torch.matmul(q, k.transpose(-1, -2)).float()/math.sqrt(self.dim)


def objective(scores, valid, gold):
    """Log(1+sum(exp(-positive))) + log(1+sum(exp(negative))), per pack and type."""
    def pool(x, active):
        x = x.float().masked_fill(~active, -1.e12).flatten(2)
        return torch.logsumexp(torch.cat((x, torch.zeros_like(x[:, :, :1])), dim=2), dim=2)
    return (pool(-scores, valid & gold) + pool(scores, valid & ~gold)).mean()


def test_loss(device):
    z = torch.tensor([[[[1000., -1000.], [5000., 5000.]]],
                      [[[2., 2.], [2., 2.]]]], device=device, requires_grad=True)
    mask = torch.tensor([[[[1, 1], [0, 0]]]]*2, device=device, dtype=torch.bool)
    y = torch.zeros_like(mask)
    y[0, 0, 0, 1] = True
    loss = objective(z, mask, y)
    loss.backward()
    assert math.isclose(loss.item(), (2000+math.log1p(2*math.exp(2)))/2, abs_tol=1.e-4)
    g = z.grad.cpu().numpy()
    assert (g[:, :, 1] == 0).all() and g[0, 0, 0, 1] < 0 and (g[1, 0, 0] > 0).all()
