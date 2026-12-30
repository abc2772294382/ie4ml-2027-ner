"""Single-hop proposal network. Use a deterministic single-threaded CPU process."""
import os
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if not __debug__ or not sys.dont_write_bytecode:
    raise RuntimeError("Use python -B with assertions enabled")
assert not torch.cuda.is_initialized()
assert torch.get_num_threads() == 1
assert torch.__version__.split("+")[0] == "2.8.0" and torch.version.cuda is None
assert np.__version__ == "1.26.4"
assert os.environ.get("PYTHONHASHSEED") == "0"
torch.use_deterministic_algorithms(True)
SEEDS = (45, 145)
EPOCHS = 16
sentences_per_step = 256


def tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a))


def normal(x):
    assert x.ndim == 2 and x.shape[1] == 43 and not np.any(x[:, 10:20]) and np.isfinite(x).all()
    center = x.astype("d").mean(0)
    sd = x.astype("d").std(0)
    assert x.shape[0] > 1
    # No test variance is used, even for columns constant in the training split.
    sd[np.ptp(x, axis=0) == 0] = 0.0
    scale = np.divide(1.0, sd, where=sd > 0, out=np.zeros_like(sd))
    return center, scale


def transform(x, center, scale):
    assert np.isfinite(x).all() and not np.any(x[:, 10:20])
    return np.clip((x.astype("d") - center) * scale, -6.0, 6.0).astype("<f4")


def intervals(ptr, ids):
    """Global rows and local offsets after shuffling a batch of complete sentences."""
    a = ptr[ids]
    n = ptr[ids + 1] - a
    start = np.r_[0, np.cumsum(n)]
    ix = np.arange(start[-1]) + np.repeat(a - start[:-1], n)
    return ix, a - start[:-1]


class Graph:
    """Join only directly intersecting spans in the same document and sentence."""

    def __init__(self, c, global_ids):
        assert (
            c.shape == (len(global_ids), 5)
            and np.all(c >= 0)
            and np.all(c[:, 2] <= c[:, 3])
            and c[:, 4].max() < 10
        )
        m = global_ids.astype(np.int64) * 1000000 + c[:, 1].astype(np.int64)
        assert c[:, 1].max() < 1000000
        p = self.ptr = np.r_[0, 1 + np.flatnonzero(m[:-1] != m[1:]), len(m)]
        assert len(p) - 1 == len(np.unique(m))
        arr = c.tolist()
        assert len(set((int(d), s, l, r, k) for d, (_, s, l, r, k) in zip(global_ids, arr))) == len(
            c
        )
        n = len(c)
        edge = []
        per = [0]
        for ll, rr in zip(p[:-1].tolist(), p[1:].tolist()):
            for i in range(ll, rr):
                _, s, a, b, t = arr[i]
                for j in range(ll, rr):
                    if i == j:
                        continue
                    _, _, l, r, g = arr[j]
                    if b < l or a > r:
                        continue
                    kind = 2 if g != t else int(j > i)
                    strength = (min(r, b) - max(l, a) + 1) / (max(r, b) - min(l, a) + 1)
                    edge.append((i, j, kind, strength))
            per.append(len(edge))
        self.e_ptr = np.array(per, np.int64)
        fields = np.asarray(edge, dtype=np.float64).reshape(-1, 4)
        self.dest, self.src, self.kind = map(lambda x: x.astype(np.int64), fields.T[:3])
        assert np.all(m[self.src] == m[self.dest]) and not (self.dest == self.src).any()
        id3 = self.dest * 3 + self.kind
        self.deg = np.bincount(id3, minlength=n * 3).reshape(-1, 3)
        mag = fields[:, 3]
        assert (mag > 0).all() and (mag <= 1.0).all()
        sums = np.bincount(id3, weights=mag, minlength=n * 3)
        self.weight = (mag / sums[id3]).astype("<f4")
        agg = np.bincount(id3, weights=self.weight, minlength=n * 3)
        if len(id3):
            assert np.max(np.abs(agg - (self.deg.ravel() > 0))) < 1e-6
        self.count = np.log1p(self.deg.astype("d")).astype("<f4")

    def __len__(self):
        return len(self.ptr) - 1

    def batch(self, sentences):
        ix, shift = intervals(self.ptr, sentences)
        ei, _ = intervals(self.e_ptr, sentences)
        offs = np.repeat(shift, self.e_ptr[sentences + 1] - self.e_ptr[sentences])
        i = self.dest[ei] - offs
        j = self.src[ei] - offs
        assert np.array_equal(ix[i], self.dest[ei]) and np.array_equal(ix[j], self.src[ei])
        return (
            tensor(ix),
            tensor(3 * i + self.kind[ei]),
            tensor(i),
            tensor(j),
            tensor(self.weight[ei, None]),
            tensor(self.count[ix]),
        )

    def batches(self, order):
        for j in range(0, len(self), sentences_per_step):
            yield self.batch(order[j : j + sentences_per_step])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(43, 32), nn.SiLU())
        self.read = nn.Sequential(
            nn.Linear(131, 48),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x, edges):
        ix, id3, dst, src, w, deg = edges
        h = self.encode(x.index_select(0, ix))
        z = h.index_select(0, src) * w
        h2 = h.new_zeros(len(ix) * 3, 32).index_add_(0, id3, z).reshape(len(ix), 96)
        return self.read(torch.cat((h, h2, deg), dim=-1)).flatten()


def samples(n, seed):
    rs = np.random.default_rng(seed)
    return np.stack([rs.permutation(n).astype("<i8") for _ in range(EPOCHS)])


def state(m):
    return {k: v.detach().numpy().copy() for k, v in m.state_dict().items()}


def load(d):
    m = Net()
    m.load_state_dict({k: tensor(v) for k, v in d.items()}, strict=True)
    assert all(np.array_equal(v, d[k]) for k, v in state(m).items())
    return m.eval()


def train(graph, x, y, seed):
    assert (
        x.dtype == np.float32
        and len(x) == graph.ptr[-1]
        and y.shape == (len(x),)
        and set(np.unique(y)) == {0.0, 1.0}
    )
    torch.random.default_generator.manual_seed(seed)
    net = Net().train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01, foreach=False)
    xt = tensor(x)
    truth = tensor(y.astype(np.float32))
    epochs = samples(len(graph), seed)
    losses = []
    steps = 0
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS - 1, eta_min=0.0003)
    for e, seq in enumerate(epochs):
        assert np.array_equal(np.sort(seq), np.arange(len(graph)))
        total = 0.0
        visits = 0
        rate = opt.param_groups[0]["lr"]
        for b in graph.batches(seq):
            idx = b[0]
            visits += len(idx)
            opt.zero_grad(set_to_none=True)
            logit = net(xt, b)
            loss = F.binary_cross_entropy_with_logits(logit, truth.index_select(0, idx))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 2.0, error_if_nonfinite=True, foreach=False
            )
            if not steps:
                assert all(p.grad is not None for p in net.parameters())
            total += loss.item() * len(idx)
            steps += 1
            opt.step()
        if e < EPOCHS - 1:
            sched.step()
        assert visits == len(x) and np.isfinite(total) and total >= 0
        losses.append([rate, total / visits])
    assert np.isclose(losses[0][0], 0.003) and np.isclose(losses[-1][0], 0.0003)
    d = state(net)
    assert all(np.isfinite(v).all() for v in d.values())
    return d


@torch.no_grad()
def predict(d, g, x):
    net = load(d)
    xt = tensor(x)
    z = torch.empty(len(x), dtype=torch.float32)
    nextrow = 0
    for b in g.batches(np.arange(len(g))):
        ix = b[0]
        assert torch.equal(ix, torch.arange(nextrow, nextrow + len(ix)))
        z[ix] = net(xt, b)
        nextrow += len(ix)
    assert nextrow == len(x) and bool(torch.isfinite(z).all())
    return torch.sigmoid(z.double()).numpy()
