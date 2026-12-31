"""Лексические признаки и оценка ответа по частотам слов и биграмм."""

import json
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDRegressor
from sklearn.model_selection import KFold

from .common import samples

token = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\w\s]", re.IGNORECASE)


def view(a):
    end = a.rsplit("</think>", 1)[-1].strip()
    z = end if len(end) <= 1500 else end[:630] + " " + end[-870:]
    # Числа сводим к одному обозначению, начало и конец отмечаем отдельно.
    raw = token.findall(z.lower())
    if not raw:
        return "empty_response"
    w = ["num" if s.isdigit() else s for s in raw]
    return " ".join(w + ["begin" + s for s in w[:7]] + ["end" + s for s in w[-8:]])


def build(root):
    cache = root / "full-cache"
    data = root / "verifier"
    data.mkdir(exist_ok=True)
    d = dict(np.load(root / "matrices" / "records.npz"))
    with (root / "matrices" / "questions.jsonl").open(encoding="utf8") as f:
        qs = [json.loads(line) for line in f]
    ids = {(t, i, q): k for k, (t, i, q) in enumerate(zip(d["task"], d["index"], qs))}
    n, m = d["eligible"].shape
    vec = HashingVectorizer(
        n_features=2**18,
        token_pattern=None,
        tokenizer=str.split,
        lowercase=False,
        ngram_range=(1, 2),
        dtype=np.float32,
        binary=True,
        alternate_sign=False,
    )
    rows = [None] * (n * m)
    for r in json.loads((cache / "manifest.json").read_text(encoding="utf8"))["runs"]:
        j = d["models"].tolist().index(r["model"])
        with (cache / r["file"]).open(encoding="utf8") as f:
            for line in f:
                ix, q, a, _, _ = json.loads(line)
                i = ids[r["task"], ix, q]
                rows[i * m + j] = view(a)
    assert sum(s is not None for s in rows) == d["eligible"].sum()
    print("Всего строк", len(rows), flush=True)
    for k in range(m):
        block = vec.transform([s or "" for s in rows[k::m]]).tocsr()
        sparse.save_npz(data / f"lex{k}.npz", block, compressed=False)
        print("Сохранена матрица", k, block.nnz, flush=True)


def fit(root, more=False):
    d = dict(np.load(root / "matrices" / "records.npz"))
    folder = root / "verifier"
    X = sparse.vstack(
        [sparse.load_npz(folder / f"lex{j}.npz") for j in range(len(d["models"]))], format="csr"
    )
    n, m = d["y"].shape
    print("Размер матрицы", X.shape, X.nnz, flush=True)
    for seed, tr, te in samples(d, more):
        y = d["y"][tr]
        _, g = np.unique(d["task"][tr], return_inverse=True)
        oof = np.zeros((n, m), dtype=np.float32)
        for k, (a, b) in enumerate(KFold(3, shuffle=True, random_state=seed).split(tr)):
            y0 = y[a]
            group = g[a]
            center = y0 - np.nanmean(y0, axis=1, keepdims=True)
            for t in np.unique(group):
                z = center[group == t]
                center[group == t] -= np.nansum(z, 0) / np.isfinite(z).sum(0).clip(1)
            ii, jj = np.where(np.isfinite(y0))
            ix = n * jj + tr[a[ii]]
            fit = SGDRegressor(
                loss="squared_error",
                alpha=1.0e-5,
                fit_intercept=False,
                learning_rate="constant",
                eta0=0.21,
                max_iter=5,
                tol=None,
                average=True,
                random_state=seed + k,
            )
            fit.fit(X[ix], center[ii, jj].astype("f"))
            # Каждая строка зависит только от своего ответа. При выборе
            # модели её оценка доступна лишь после оплаты вызова.
            pred = fit.predict(X).reshape(m, n).T
            np.clip(pred, -0.7, 0.7, out=pred)
            oof[tr[b]] = pred[tr[b]]
            oof[te] += pred[te] / 3
        np.save(folder / f"language{seed}.npy", oof)
        print("Лексическая оценка", seed, flush=True)
