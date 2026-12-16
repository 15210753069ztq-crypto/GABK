import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .data import MK, PRE_END, build_data

BAND_H = (1, 2, 3, 5, 8)
CAP = 2000


class BandNet(nn.Module):
    def __init__(self, n_mkt, hid=32):
        super().__init__()
        self.emb = nn.Embedding(n_mkt, 4)
        self.gru = nn.GRU(3, hid, batch_first=True)
        d = hid + 5
        self.mu = nn.Linear(d, 1)
        self.band = nn.Sequential(nn.Linear(d + 2, 32), nn.ReLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.mu.weight)
        nn.init.zeros_(self.mu.bias)
        nn.init.zeros_(self.band[-1].weight)
        nn.init.constant_(self.band[-1].bias, float(np.log(np.log(10.0))))

    def forward(self, x, mid, fq, h):
        _, hh = self.gru(x)
        z = torch.cat([hh[-1], self.emb(mid), fq[:, None]], 1)
        lh = torch.log(h.float())[:, None]
        return self.mu(z)[:, 0], self.band(torch.cat([z, lh, lh ** 2], 1))[:, 0]


def tens(A, idx):
    return (torch.from_numpy(A['X'][idx]), torch.from_numpy(A['mid'][idx]).long(),
            torch.from_numpy(A['fq'][idx]), torch.from_numpy(A['h'][idx]).long(),
            torch.from_numpy(A['y'][idx]))


def losses(model, x, mid, fq, h, y):
    mu, lq = model(x, mid, fq, h)
    u = torch.log(torch.abs(y - mu.detach()) + 0.01) - lq
    pin = torch.maximum(0.9 * u, (0.9 - 1) * u)
    return torch.abs(y - mu), pin


def joint(model, *data):
    absolute, pin = losses(model, *data)
    return absolute + pin


@torch.no_grad()
def eval_pin(model, A, idx):
    if not len(idx):
        return np.nan
    model.eval()
    _, pin = losses(model, *tens(A, idx))
    return float(pin.mean())


@torch.no_grad()
def predict(model, A, idx):
    model.eval()
    if len(idx) == 0:
        return np.zeros(0), np.zeros(0)
    x, mid, fq, h, _ = tens(A, idx)
    mu, lq = model(x, mid, fq, h)
    return mu.numpy(), lq.numpy()


def band_matrix(model, A, idx):
    x, mid, fq, _, _ = tens(A, idx)
    out = []
    for anchor in BAND_H:
        h = torch.full((len(idx),), anchor, dtype=torch.long)
        _, lq = model(x, mid, fq, h)
        out.append(lq)
    return torch.stack(out, 1)


class Memory:
    def __init__(self, rng):
        self.rng = rng
        self.items, self.grp = [], []
        self.seen_g = np.zeros(4)
        self.band_of = {}

    def add(self, i, g):
        self.seen_g[g] += 1
        if len(self.items) < CAP:
            self.items.append(i)
            self.grp.append(g)
            return
        grp = np.array(self.grp)
        cnt = np.bincount(grp, minlength=4)
        largest = np.flatnonzero(cnt == cnt.max())
        if g not in largest:
            j = self.rng.choice(np.flatnonzero(np.isin(grp, largest)))
            self.items[j], self.grp[j] = i, g
        elif self.rng.random() < cnt[g] / self.seen_g[g]:
            j = self.rng.choice(np.flatnonzero(grp == g))
            self.items[j], self.grp[j] = i, g

    @torch.no_grad()
    def store(self, model, A, rows):
        for i in rows:
            self.add(i, A['g'][i])
        if not len(rows):
            return
        live = set(self.items)
        for i in self.band_of.keys() - live:
            del self.band_of[i]
        # 保留整批计算顺序，仅复制最终留池的行。
        for i, v in zip(rows, band_matrix(model, A, rows).numpy()):
            if i in live:
                self.band_of[i] = v.copy()
        assert self.band_of.keys() == live and len(live) == len(self.items) <= CAP


def train(seed, icap=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(2)
    A = build_data(icap)
    n, nm = len(A['y']), len(MK)
    model = BandNet(nm)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    pre = np.flatnonzero(A['date'] < PRE_END)
    for _ in range(30):
        perm = rng.permutation(pre)
        for b in range(0, len(perm), 256):
            loss = joint(model, *tens(A, perm[b:b + 256])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    mem = Memory(rng)
    params = tuple(model.parameters())
    mem.store(model, A, pre[np.argsort(A['date'][pre], kind='stable')])
    mu_all, lq_all = np.full(n, np.nan), np.full(n, np.nan)
    annual = {}
    years = pd.DatetimeIndex(A['date']).year.values
    issue_m = pd.DatetimeIndex(A['issue']).to_period('M')
    date_m = pd.DatetimeIndex(A['date']).to_period('M')
    months = pd.period_range('2017-01', '2026-09', freq='M')
    for M in months:
        idx = np.flatnonzero((issue_m == M) & (A['issue'] >= PRE_END))
        mu_all[idx], lq_all[idx] = predict(model, A, idx)

        # 月末更新包含跨越预训练截止日的揭晓样本，按原数组顺序抽样。
        newall = np.flatnonzero((date_m == M) & (A['date'] >= PRE_END))
        if len(newall):
            model.train()
            buf = np.array(mem.items)
            for _ in range(20):
                fresh = rng.choice(newall, min(32, len(newall)), replace=False)
                old = rng.choice(buf, min(32, len(buf)), replace=False)
                loss = joint(model, *tens(A, np.r_[fresh, old])).mean()
                if len(old):
                    keep = np.stack([mem.band_of[i] for i in old])
                    cur = band_matrix(model, A, old)
                    loss = loss + ((cur - torch.tensor(keep)) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
            mem.store(model, A, newall)
        if M.month == 12 or M == months[-1]:
            row = {}
            for y in range(2014, 2027):
                iy = np.flatnonzero(years == y)
                row[f'all_{y}'] = eval_pin(model, A, iy)
                row[f'long_{y}'] = eval_pin(model, A, iy[A['h'][iy] > 1])
            annual[M.year] = row

    pred = pd.DataFrame(dict(mkt=A['mkt'], date=A['date'], issue=A['issue'], r=A['r'], sig=A['sig'],
                             h=A['h'], g=A['g'], k=A['k'], y=A['y'], mu=mu_all, lq=lq_all, freq=A['fq']))
    return pred, pd.DataFrame(annual).T
