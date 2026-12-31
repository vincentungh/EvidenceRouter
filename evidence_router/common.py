"""Разбиения данных, начальная оценка качества и прогноз стоимости."""

import csv
import json
import random

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor


def samples(d, more):
    """Каждое разбиение исключает из обучения все варианты тестового идентификатора."""
    if not more:
        for k, seed in enumerate(d["seeds"]):
            yield int(seed), np.flatnonzero(d["train"][k]), np.flatnonzero(d["test"][k])
    else:
        key = list(zip(d["task"], d["splits"], d["index"]))
        for seed in (314159, 271828, 161803, 141421, 173205):
            rng = random.Random(seed)
            te = []
            for t in dict.fromkeys(d["task"]):
                ids = sorted(np.flatnonzero(d["task"] == t), key=d["index"].__getitem__)
                rng.shuffle(ids)
                te.extend(ids[int(0.7 * len(ids)) :])
            held = {key[i] for i in te}
            yield (
                seed,
                np.array([i for i, k in enumerate(key) if k not in held]),
                np.array(sorted(te)),
            )


def predict(x, y, c, t, xt, seed):
    """По признакам вопроса оцениваем качество и цену до получения ответа."""
    groups, g, count = np.unique(t, return_inverse=True, return_counts=True)
    est = ExtraTreesClassifier(
        n_estimators=58, min_samples_leaf=2, max_features=0.35, random_state=seed, n_jobs=2
    )
    pr = est.fit(x, g).predict_proba(xt)

    def groupmean(z):
        return np.stack(
            [
                np.nansum(z[g == i], axis=0) / np.maximum(1, np.isfinite(z[g == i]).sum(0))
                for i in range(len(count))
            ]
        )

    avg = groupmean(y)
    fees = groupmean(c)
    cc = np.where(np.isfinite(c), c, fees[g])
    sc = cc.mean(0).clip(min=1.0e-6)

    def reg(z, leaf):
        return (
            ExtraTreesRegressor(
                n_estimators=74,
                min_samples_leaf=leaf,
                max_features=0.36,
                n_jobs=2,
                random_state=seed,
            )
            .fit(x, z)
            .predict(xt)
        )

    costs = (0.92 * reg(cc / sc, 15) * sc + 0.08 * pr @ fees).clip(min=1.0e-6)
    z = y - np.nanmean(y, axis=1, keepdims=True)
    mu = groupmean(z)
    delta = reg(np.where(np.isfinite(z), z, mu[g]), 26)
    q = pr @ avg + 0.30 * (delta - pr @ mu)
    scale = pr @ (len(g) / (len(groups) * count))
    return q, costs, scale, pr, g, avg, mu


def new_log(file):
    log = csv.writer(file)
    log.writerow(["seed", "dataset", "index", "model", "split", "config", "calls"])
    return log


def record(d, log, seed, name, te, calls, pick):
    names = d["models"].tolist()
    for i, s, w in zip(te, calls, pick, strict=True):
        if w not in s or len(set(s)) != len(s) or not d["eligible"][i, list(s)].all():
            raise ValueError("Ошибка в списке вызовов")
        log.writerow(
            [
                seed,
                d["task"][i],
                d["index"][i],
                names[w],
                d["splits"][i],
                name,
                json.dumps([names[j] for j in s], separators=(",", ":")),
            ]
        )
