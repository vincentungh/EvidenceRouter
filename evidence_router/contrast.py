"""Вероятность победы над случайным соперником без учёта ничьих.

Вес каждой пары пропорционален разнице баллов. Для частичного зачёта
разница в полбалла даёт половину веса полной победы.
"""

import lightgbm as lgb
import numpy as np
from scipy.special import expit, logit
from sklearn.model_selection import KFold

from .common import samples
from .ratings import mean


def train_contrast(z, y, g, seed):
    ok = np.isfinite(y)
    prior = mean(y, g)
    # Даём сильным соперникам больший вес, но учитываем и остальных.
    ref = np.exp(7 * prior[g]) * ok
    ref /= ref.sum(1, keepdims=True)
    gap = np.nan_to_num(y[:, :, None] - y[:, None, :])
    wins = (np.maximum(gap, 0) * ref[:, None, :]).sum(2)
    loss = (np.maximum(-gap, 0) * ref[:, None, :]).sum(2)
    w = wins + loss
    a, b = np.where(w > 1e-7)
    offset = np.stack(
        [np.log((wins[g == k].sum(0) + 0.75) / (loss[g == k].sum(0) + 0.75)) for k in np.unique(g)]
    )
    mu = np.stack([z[g == v, :, :85].mean(0) for v in range(len(prior))])
    sd = np.stack([z[g == v, :, :85].std(0) for v in range(len(prior))]).clip(0.06)

    def feat(r, t, j):
        return np.column_stack([r, ((r[:, :85] - mu[t, j]) / sd[t, j]).clip(-6, 6), t, j]).astype(
            "f"
        )

    f = feat(z[a, b], g[a], b)
    count = np.bincount(g)
    weight = w[a, b] * (np.mean(count) / count[g[a]]) ** 0.5
    weight /= weight.mean()
    data = lgb.Dataset(f, label=wins[a, b] / w[a, b], weight=weight, init_score=offset[g[a], b])
    params = {
        "objective": "cross_entropy",
        "learning_rate": 0.06,
        "num_leaves": 21,
        "min_data_in_leaf": 52,
        "lambda_l2": 2.0,
        "feature_fraction": 0.66,
        "verbosity": -1,
        "seed": seed,
        "force_col_wise": True,
        "num_threads": 3,
    }
    fit = lgb.train(params, data, num_boost_round=154)

    def answer(r, t, j):
        return fit.predict(feat(r, t, j), raw_score=True, num_threads=3)

    return answer


def fit(root, more=False):
    folder = root / "verifier"
    d = dict(np.load(root / "matrices" / "records.npz"))
    with np.load(root / "matrices" / "replies.npz") as saved:
        ar = dict(saved)
    assert all(np.array_equal(d[k], ar[k]) for k in ("models", "task", "eligible", "index"))
    z = np.concatenate(
        [
            ar["reply"],
            np.log1p(ar["novelty"]),
            ar["style"],
            np.load(folder / "structure.npy"),
            np.load(folder / "claims.npz")["solo"],
            np.load(folder / "ground.npy"),
        ],
        2,
    )
    for seed, tr, te in samples(d, more):
        pack = dict(np.load(folder / f"rating{seed}.npz"))
        assert np.array_equal(pack["tr"], tr) and np.array_equal(pack["te"], te)
        y = d["y"][tr]
        valid = d["eligible"][te]
        q, g, h, avg = [pack[k] for k in ("q", "g", "h", "prior")]
        ztr = z[tr]
        lex = np.load(folder / f"language{seed}.npy")
        raw = np.full(y.shape, np.nan)
        for k, (u, v) in enumerate(KFold(2, shuffle=True, random_state=seed).split(tr)):
            func = train_contrast(ztr[u], y[u], g[u], seed + k + 10)
            a, b = np.where(np.isfinite(y[v]))
            ii = v[a]
            raw[ii, b] = func(ztr[ii, b], g[ii], b)
        func = train_contrast(ztr, y, g, seed + 12)
        i, j = np.where(valid)
        er = np.full(valid.shape, np.nan)
        er[i, j] = func(z[te[i], j], h[i], j)
        a = raw + 0.9 * lex[tr]
        b = er + 0.9 * lex[te]
        # Сдвиг подбираем по прогнозам для отложенных частей обучающей выборки.
        offset = []
        for k, target in enumerate(avg):
            r = a[g == k]
            lo = np.full(y.shape[1], -12.0)
            hi = -lo
            for _ in range(22):
                mid = (lo + hi) * 0.5
                val = np.nansum(expit(r + mid), 0) / np.maximum(np.isfinite(r).sum(0), 1)
                lo, hi = np.where(val < target, mid, lo), np.where(val < target, hi, mid)
            offset.append((lo + hi) * 0.5)
        off = np.stack(offset)
        alt_oof = expit(a + off[g])
        alt_score = expit(b + off[h] + logit(q.clip(0.01, 0.99)) - logit(avg[h].clip(0.01, 0.99)))
        assert np.array_equal(valid, np.isfinite(alt_score))
        np.savez(folder / f"contrast{seed}.npz", oof=alt_oof, cache=alt_score)
        print("Парное сравнение", seed, flush=True)
