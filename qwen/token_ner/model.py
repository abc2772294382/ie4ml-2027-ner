import torch
import torch.nn.functional as F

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
