import json
from pathlib import Path

import chinese_calendar as cc
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / 'data'
MK = ['SH', 'BJ', 'SZ', 'TJ', 'CQ', 'FJ', 'GD', 'HB', 'CEA']
SYSTEMS = {18: 'SZ', 19: 'SH', 20: 'BJ', 21: 'GD', 23: 'TJ',
           24: 'HB', 25: 'CQ', 26: 'FJ', 14: 'CEA'}
EX_CODE = {'BJ': 'BEA', 'SH': 'SHEA', 'GD': 'GDEA', 'HB': 'HBEA',
           'TJ': 'TJEA', 'SZ': 'SZEA', 'CQ': 'CQEA', 'FJ': 'FJEA'}
EX_START = pd.Timestamp('2021-01-04')
PRE_END = pd.Timestamp('2017-01-01')
L = 20


def _exchange():
    d = pd.read_csv(DATA / 'market_panel_daily.csv', encoding='utf-8-sig', parse_dates=['trade_date'])
    d = d[(d.trade_date.dt.weekday < 5) & (d.trade_volume > 0) & (d.avg_price > 0)]
    # 收盘价仅用于剔除偏差过大的均价。
    bad = (d.close > 0) & ((d.avg_price / d.close - 1).abs() > 0.3)
    return d[~bad]


def _sh_days():
    s = pd.read_excel(DATA / '碳价格与配额.xlsx')
    s['TradingDate'] = pd.to_datetime(s.TradingDate)
    s = s[s.TradingDate.dt.weekday < 5].drop_duplicates('TradingDate').set_index('TradingDate').sort_index()
    return set(pd.to_numeric(s['收盘价'], errors='coerce').dropna().index)


def _drop_spikes(p):
    for _ in range(2):
        r = np.diff(np.log(p.values))
        bad = [i + 1 for i in range(len(r) - 1)
               if abs(r[i]) > 0.15 and r[i] * r[i + 1] < 0 and abs(r[i] + r[i + 1]) < 0.3 * abs(r[i])]
        if not bad:
            break
        p = p.drop(p.index[bad])
    return p


def _icap(icap):
    path = Path(icap).expanduser() if icap is not None else DATA / 'icap_systems.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing ICAP file: {path}. Supply an authorized JSON via --icap.')
    try:
        with path.open(encoding='utf-8-sig') as f:
            records = json.load(f)
    except ValueError as exc:
        raise ValueError(f'Invalid ICAP JSON in {path}: {exc}') from exc
    if not isinstance(records, list) or not all(
            isinstance(s, dict) and type(s.get('id')) is int for s in records):
        raise ValueError('Expected an ICAP array of systems with integer IDs.')
    systems = {s['id']: s for s in records}
    prices = {}
    for sid, m in SYSTEMS.items():
        try:
            d = systems[sid]['values']['secondary']
            if not isinstance(d, dict) or not d:
                raise ValueError('expected a nonempty date mapping')
            values = {}
            for k, v in d.items():
                day = pd.Timestamp(k)
                if pd.isna(day) or day.tz is not None or not isinstance(v, list) or len(v) < 3:
                    raise ValueError(f'expected date and [USD, EUR, local] at {k}')
                price = v[2]
                if price is None:
                    continue
                if type(price) not in (int, float) or not np.isfinite(price):
                    raise ValueError(f'invalid local price at {k}')
                if price > 0:
                    values[day] = price
            if not values:
                raise ValueError('no positive local prices')
            prices[m] = pd.Series(values).sort_index()
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'Missing or invalid ICAP {m} (id {sid}) values.secondary: {exc}') from exc
    return prices


def load_panel(icap=None):
    raw = _icap(icap)
    ex, sh_days = _exchange(), _sh_days()
    prices, rets = {}, {}
    for m, p in raw.items():
        p = p[~p.index.duplicated(keep='last')]
        p = p[p.index.weekday < 5]
        old = p[p.index < EX_START] if m in EX_CODE else p
        if m == 'SZ':
            old = old.iloc[:0]
        elif m == 'SH':
            old = old[old.index.isin(sh_days)]
        else:
            old = old[old.diff().ne(0)]
        if m in EX_CODE:
            e = ex[ex.exchange_code == EX_CODE[m]].set_index('trade_date')['avg_price'].sort_index()
            e = e[~e.index.duplicated(keep='last')]
            p = pd.concat([old, e[e.index >= EX_START]]).sort_index()
        else:
            p = old
        p = _drop_spikes(p)
        prices[m] = p
        gap = p.index.to_series().diff().dt.days
        rets[m] = np.log(p).diff()[gap <= 14].dropna()
    return prices, rets


def build_stream(market, p, r, od):
    pos = pd.Series(np.arange(len(od)), index=od)
    tpos = pos.reindex(p.index)
    if tpos.isna().any():
        raise ValueError(f'{market}: 成交日不在开市日历中 {tpos[tpos.isna()].index[:3].tolist()}')
    tpos = tpos.astype(int)
    traded = np.zeros(len(od), dtype=bool)
    traded[tpos.values] = True
    ctr = np.concatenate([[0], np.cumsum(traded)])
    prev_pos = tpos.shift(1)
    h = (tpos - prev_pos).reindex(r.index).astype(int)
    issue = prev_pos.reindex(r.index).astype(int).values
    freq = (ctr[issue + 1] - ctr[np.maximum(issue - 19, 0)]) / 20.0
    sig = pd.Series(np.abs(r.values)).ewm(alpha=0.06, min_periods=20).mean().shift(1).values
    d = pd.DataFrame(dict(r=r.values, h=h.values, freq=freq, sig=sig), index=r.index).dropna()
    d['sig'] = np.maximum(d.sig, 1e-5)
    d['g'] = pd.cut(d.h, [0, 1, 2, 5, 10 ** 6], labels=False)
    d['k'] = pd.cut(d.freq, [-1, 0.7, 0.95, 2], labels=False)
    return d


def build_data(icap=None):
    P, R = load_panel(icap)
    days = pd.bdate_range('2013-01-01', '2026-12-31')
    od = days[[not cc.is_holiday(d.date()) for d in days]]
    rows = []
    for j, m in enumerate(MK):
        d = build_stream(m, P[m], R[m], od)
        pidx = P[m].index
        issue = pidx[np.searchsorted(pidx.values, d.index.values) - 1]
        rn = (d.r / d.sig).values
        lh = np.log(d.h.values)
        fq = d.freq.values
        n = len(d)
        X = np.zeros((n, L, 3), np.float32)
        for i in range(n):
            a = max(0, i - L)
            k = i - a
            if k:
                X[i, L - k:, 0] = np.clip(d.r.values[a:i] / d.sig.values[i], -10, 10)
                X[i, L - k:, 1] = lh[a:i]
                X[i, L - k:, 2] = fq[a:i]
        rows.append(dict(mkt=np.full(n, m), mid=np.full(n, j), date=d.index.values, issue=issue.values,
                         r=d.r.values, sig=d.sig.values, g=d.g.values.astype(int),
                         h=d.h.values.astype(int), k=d.k.values.astype(int),
                         y=np.clip(rn, -20, 20).astype(np.float32), X=X, fq=fq.astype(np.float32)))
    return {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}
