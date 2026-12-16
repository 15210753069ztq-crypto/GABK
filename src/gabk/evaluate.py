import numpy as np
import pandas as pd

from .data import MK, PRE_END


def interval(d):
    err = abs(d.r - d.mu*d.sig).to_numpy()
    scale = np.maximum(d.sig*np.exp(d.lq), 1e-6).to_numpy()
    score = err/scale
    c = np.log(max(np.quantile(score[:250], .9), 1e-3))
    gap, liq = np.zeros(4), np.zeros(3)
    q = np.empty(len(d))
    for i, (g, k) in enumerate(zip(d.g, d.k)):
        q[i] = np.exp(c + gap[g] + liq[k])
        delta = float(score[i] > q[i]) - .1
        c += .02*delta
        gap[g] += .05*delta
        liq[k] += .05*delta
    b = q*scale
    return d[['mkt', 'h', 'g']].assign(miss=(err>b).astype(float), width=2*b,
                                       wink=2*b+20*np.maximum(err-b, 0)).iloc[250:]


def evaluate(path, annual):
    p = pd.read_csv(path, parse_dates=['issue', 'date'])
    valid = p.issue >= PRE_END
    d = p.loc[valid]
    if p.loc[~valid, ['mu', 'lq']].notna().any().any() or not np.isfinite(d[['mu', 'lq']]).all().all():
        raise ValueError('Invalid predictions. Check the input dates against the training period.')
    if set(d.mkt) != set(MK) or p.duplicated(['mkt', 'date']).any() or not all(
            x.date.is_monotonic_increasing for _, x in p.groupby('mkt')):
        raise ValueError('Expected nine markets with unique, ordered trade dates.')
    z = np.log(abs(d.y-d.mu)+.01)-d.lq
    pin = np.maximum(.9*z, -.1*z)
    row = dict(pin=pin.mean(), pin_long=pin[d.h>1].mean())
    if list(annual.index) != list(range(2017, 2027)) or annual.shape[1] != 26 or not np.isfinite(annual).all().all():
        raise ValueError('Incomplete annual pinball losses. Check ICAP date coverage and long gaps.')
    row['forget_long'] = np.mean([
        annual.loc[2026, f'long_{y}'] - annual.loc[max(y, 2017):, f'long_{y}'].min()
        for y in range(2014, 2026)])
    row['bwt_all'] = np.mean([
        annual.loc[2026, f'all_{y}'] - annual.loc[y, f'all_{y}']
        for y in range(2017, 2026)])
    e = pd.concat([interval(x) for _, x in d.groupby('mkt')])
    if not len(e) or not np.isfinite(e.wink).all():
        raise ValueError('No valid calibrated evaluation.')
    cell = e.groupby(['mkt', 'g']).miss.agg(['count', 'mean'])
    row.update(gap_dev=(e.groupby('g').miss.mean()-.1).abs().mean(),
               mkt_gap_dev=(cell.loc[cell['count']>=20, 'mean']-.1).abs().mean(),
               roll60=e.groupby('mkt').miss.apply(lambda x: 1-x.rolling(60).mean().max()).mean(),
               width_long=e.width[e.h>1].mean(), wink=e.wink.mean(), wink_long=e.wink[e.h>1].mean())
    return pd.DataFrame([row]), cell.rename(columns={'mean': 'miss_rate'}).reset_index()
