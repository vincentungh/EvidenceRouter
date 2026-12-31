"""Калибровка отдельного ответа по обучающей выборке."""

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold

from .common import predict, samples


def mean(z, g):
    return np.stack(
        [
            np.nansum(z[g == v], 0) / np.maximum(1, np.isfinite(z[g == v]).sum(0))
            for v in np.unique(g)
        ]
    )


def train(z, y, g, seed, whole):
    valid = np.isfinite(y)
    a, b = np.where(valid)
    # Сравниваем ответ с сильными конкурентами и частично учитываем саму оценку.
    prior = mean(y, g)
    weight = np.exp(6 * prior[g]) * valid
    weight /= weight.sum(1, keepdims=True)
    quality = y - 0.81 * np.nansum(y * weight, axis=1, keepdims=True)
    quality -= mean(quality, g)[g]
    avg = np.stack([z[g == k, :, :95].mean(0) for k in range(len(prior))])
    std = np.stack([z[g == k, :, :95].std(0) for k in range(len(prior))]).clip(0.07)

    def feat(v, t, j):
        surprise = ((v[:, :95] - avg[t, j]) / std[t, j]).clip(-7, 7)
        return np.column_stack((v, surprise, t, j)).astype("f")

    X = feat(z[a, b], g[a], b)
    freq = np.bincount(g)
    sw = (np.mean(freq) / freq[g[a]]) ** 0.30
    sw /= sw.mean()
    fit = LGBMRegressor(
        n_estimators=158 if whole else 121,
        learning_rate=0.075,
        num_leaves=23,
        min_child_samples=36,
        colsample_bytree=0.68,
        reg_lambda=2.3,
        n_jobs=3,
        verbosity=-1,
        random_state=seed,
        force_col_wise=True,
    )
    fit.fit(X, quality[a, b], sample_weight=sw)
    return lambda v, t, j: fit.booster_.predict(feat(v, t, j), num_threads=3)


def shift(z, mu):
    # Подбираем сдвиг для каждой модели по её среднему баллу на обучении.
    lo = np.full(z.shape[1], -2.0)
    hi = -lo
    for k in range(20):
        mid = (lo + hi) * 0.5
        s = np.clip(z + mid, 0.002, 0.998)
        est = np.nansum(s, 0) / np.maximum(1, np.isfinite(z).sum(0))
        lo, hi = np.where(est < mu, mid, lo), np.where(est < mu, hi, mid)
    return np.where(np.isfinite(z).any(0), (lo + hi) * 0.5, mu)


def calibrate(root, extra=False):
    folder = root / "verifier"
    d = dict(np.load(root / "matrices" / "records.npz"))
    with np.load(root / "matrices" / "replies.npz") as saved:
        ar = dict(saved)
    assert all(np.array_equal(d[k], ar[k]) for k in ("models", "task", "eligible", "index"))
    signals = [
        ar["reply"],
        np.log1p(ar["novelty"]),
        ar["style"],
        np.load(folder / "structure.npy"),
        np.load(folder / "claims.npz")["solo"],
    ]
    z = np.concatenate(signals, 2)
    for seed, tr, te in samples(d, extra):
        assert not np.intersect1d(tr, te).size and len(te) == 3738
        y = d["y"][tr]
        c = d["c"][tr]
        valid = d["eligible"][te]
        prior, p, weights, pr, g, avg, _ = predict(
            d["x"][tr], y, c, d["task"][tr], d["x"][te], seed
        )
        h = pr.argmax(1)
        q = (0.68 * prior + 0.32 * avg[h]).clip(0.001, 0.999)
        lex = np.load(folder / f"language{seed}.npy")
        # У каждого обучающего примера есть прогноз модели, которая его не видела.
        oof = np.full(y.shape, np.nan)
        for k, (u, v) in enumerate(KFold(3, shuffle=True, random_state=seed).split(tr)):
            func = train(z[tr[u]], y[u], g[u], seed + k, False)
            a, b = np.where(np.isfinite(y[v]))
            i = v[a]
            oof[i, b] = func(z[tr[i], b], g[i], b)
        func = train(z[tr], y, g, seed, True)
        # В симуляции эту оценку можно открыть только после оплаты ответа.
        i, j = np.where(valid)
        raw = np.full(valid.shape, np.nan)
        raw[i, j] = func(z[te[i], j], h[i], j)
        train_signal = oof + 0.28 * lex[tr]
        test_signal = raw + 0.28 * lex[te]
        offsets = np.stack([shift(train_signal[g == t], avg[t]) for t in np.unique(g)])
        train_score = (train_signal + offsets[g]).clip(0.002, 0.998)
        score = (test_signal + offsets[h] + q - avg[h]).clip(0.002, 0.998)
        assert np.array_equal(valid, np.isfinite(score))
        np.savez(
            folder / f"rating{seed}.npz",
            tr=tr,
            te=te,
            q=q,
            p=p,
            weights=weights,
            h=h,
            g=g,
            prior=avg,
            oof=train_score,
            cache=score,
        )
        print("Калибровка", seed, flush=True)
