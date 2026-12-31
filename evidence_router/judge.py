"""Уточнение оценок оплаченных ответов с учётом того, когда их совпадение информативно.

Для каждого запроса рассматривается набор оплаченных ответов. При обучении
такие наборы моделируются по оценкам на отложенных блоках. При прогнозировании
вызывающий код передаёт индивидуальные и парные признаки только оплаченных ответов.
"""

import numpy as np
from lightgbm import LGBMRegressor

from .adaptive import policy
from .ratings import mean


def association(pair, y, g):
    """Оценить по группам логарифмы отношений правдоподобия для совпадений и расхождений."""
    # Совпадение выводов менее информативно, если обе модели
    # часто допускают одинаковые ошибки.
    agreement = np.maximum(0, pair[:, :, :, 0])
    available = np.isfinite(y)
    ratios = []
    for group in np.unique(g):
        subset = g == group

        def probability(sign, subset=subset):
            weight = sign[:, :, None] * available[subset, None, :]
            return ((weight * agreement[subset]).sum(0) + 2) / (weight.sum(0) + 6)

        positive, zero = (
            probability((y[subset] > 0) * available[subset]),
            probability(y[subset] == 0),
        )
        ratios.append(np.stack([np.log(positive / zero), np.log((1 - positive) / (1 - zero))], 2))
    return np.stack(ratios).astype("f")


def features(g, q, s, mask, pair, law):
    """Для каждого оплаченного вызова сравнить ответ с остальными по тому же запросу."""
    # При прогнозировании в pair передаются только доступные парные признаки.
    rows, models = np.where(mask)
    count = mask.sum(1)
    visible = mask[rows].copy()
    visible[np.arange(len(rows)), models] = False
    peer_count = visible.sum(1).clip(1)
    q = np.nan_to_num(q)
    s = np.nan_to_num(s)

    def blocks(values):
        candidate = values[rows, models]
        peer = values[rows]
        avg = (peer * visible).sum(1) / peer_count
        delta = candidate - avg
        before = np.where(visible, peer, -1)
        best = before.max(1)
        return [candidate, delta, best, candidate - best]

    columns = [count[rows], *blocks(q), *blocks(s), *blocks(s - q)]
    pairs = pair[rows, models] * visible[:, :, None]
    ratios = law[g[rows], models]
    agreement = np.maximum(pairs[:, :, 0], 0.0)
    evidence = (agreement * ratios[:, :, 0] + (1 - agreement) * ratios[:, :, 1]) * visible
    weight = np.exp(4.5 * s[rows]) * visible
    votes = weight / np.maximum(weight.sum(1, keepdims=True), 0.001)
    local_rows = np.arange(len(rows))
    first = np.where(visible, s[rows], -1).argmax(1)
    selected = pairs[local_rows, first]
    high = (agreement >= 0.62) & visible
    low = (pairs[:, :, 0] < -0.01) & visible
    columns.extend(
        [
            evidence.sum(1) / np.sqrt(peer_count),
            evidence.max(1),
            evidence.min(1),
            (votes * evidence).sum(1),
            high.sum(1),
            low.sum(1),
            (votes * high).sum(1),
            np.where(high, s[rows], -1).max(1),
            np.where(~high & visible, s[rows], -1).max(1),
            np.where(high, q[rows], -1).max(1),
            np.where(low, s[rows], -1).max(1),
            np.where(high, s[rows], 0).sum(1),
            np.where(high, s[rows], 0).sum(1) / peer_count,
        ]
    )
    # Сравниваем, насколько другие модели подтверждают каждый ответ на один и тот же запрос.
    for channel in [0, 1, 2, 3, 4, 5, 6]:
        support = (votes * pairs[:, :, channel]).sum(1)
        support_matrix = np.zeros_like(s)
        support_matrix[rows, models] = support
        columns.extend(
            [
                pairs[:, :, channel].max(1),
                support,
                selected[:, channel],
                support - np.where(visible, support_matrix[rows], -1).max(1),
            ]
        )
    return rows, models, np.column_stack(columns).astype("f")


def training_information(g, y, pair):
    """Оценить пользу каждой дополнительной модели для проверки ответа кандидата."""
    # Для каждой группы сравниваем, как часто дополнительная модель согласна
    # с кандидатом при высоких и низких баллах за его ответ.
    affinity = np.maximum(pair[..., 0], pair[..., 8]).clip(0.0, 1.0)
    information = []
    for group in np.unique(g):
        subset = g == group
        available = np.isfinite(y[subset])
        joint = available[:, :, None] & available[:, None, :]
        grade = np.nan_to_num(y[subset])

        def probability(weight, joint=joint, subset=subset):
            return ((joint * affinity[subset] * weight[:, :, None]).sum(0) + 2) / (
                (joint * weight[:, :, None]).sum(0) + 8
            )

        good = probability(grade)
        bad = probability(1 - grade)
        difference = (good - bad).clip(0, 1)
        information.append(difference / np.sqrt(0.05 + (good + bad) * (2 - good - bad) * 0.25))
    return np.stack(information)


def purchase(
    base, y, c, g, oof, q, p, weights, h, valid, buy, seen, obs, budget, seed, information
):
    """Оплатить первые вызовы и направить остаток бюджета на проверку ответов.

    Перед возвратом оценок функция buy(rows, models) должна отметить каждый
    вызов в seen и записать его оценку в obs. Затем вызывающий код может
    применить обученную модель ко всем оплаченным ответам. Параметры base
    и budget задают прогнозируемые расходы на всю партию запросов.
    """
    policy(y, c, g, oof, q, p, weights, h, valid, buy, base, seed)
    # Дополнительный ответ помогает выбрать между лидерами, даже если сам
    # не победит. Если уже есть полезное подтверждение, снижаем ценность нового.
    batch_size = len(q)
    rows = np.arange(batch_size)
    for _ in range(6):
        remaining = budget - p[seen].sum()
        if remaining < 0.02:
            break
        best = np.where(seen, obs, -10).argmax(1)
        leader = obs[rows, best]
        alternatives = np.where(~seen, q, obs)
        alternatives[~valid] = -np.inf
        alternatives[rows, best] = -5
        second = alternatives.argmax(1)
        runner_up = alternatives[rows, second]
        closeness = np.exp(-5 * np.maximum(0, leader - runner_up))
        relevance = information[h, best] + 0.6 * information[h, second]
        useful = relevance * (1.0 / (1 + np.sum(relevance * seen, axis=1))[:, None])
        gain = (
            (useful + 0.012)
            * (0.28 + q)
            * closeness[:, None]
            * (leader * (1 - leader) + 0.04)[:, None]
        )
        rank = np.where(valid & ~seen, gain * weights[:, None] / p, -np.inf)
        witness = rank.argmax(1)
        price = p[rows, witness]
        order = np.argsort(-rank[rows, witness])
        order = order[np.isfinite(rank[order, witness[order]])]
        if not len(order):
            break
        selected = order[np.cumsum(price[order]) <= remaining]
        if not len(selected):
            break
        buy(selected, witness[selected])


def signals(g, q, s, mask, pair, law, solo):
    """Добавить к сравнению ответов направленные и индивидуальные признаки."""
    rows, models, block = features(g, q, s, mask, pair, law)
    active = mask[rows].copy()
    active[np.arange(len(rows)), models] = False
    weights = np.exp(np.minimum(5 * np.nan_to_num(s[rows]), 5)) * active
    weights /= weights.sum(1, keepdims=True).clip(0.01)
    extra = []
    peer_count = active.sum(1).clip(1)
    rating = np.nan_to_num(s[rows])
    for channel in [8, 9, 10, 11, 12, 13, 14, 15]:
        alignment = pair[rows, models, :, channel] * active
        level = (weights * alignment).sum(1)
        support = np.zeros_like(q)
        support[rows, models] = level
        extra.extend(
            [
                alignment.max(1),
                level,
                alignment.sum(1) / peer_count,
                level - np.where(active, support[rows], -1).max(1),
                (alignment * rating).max(1),
            ]
        )
    for channel in [8, 9, 10, 12]:
        alignment = pair[rows, :, models, channel] * active
        extra.extend([(alignment * weights).sum(1), alignment.max(1)])
    # Модель предсказывает поправку к уже откалиброванной оценке.
    return rows, models, np.column_stack([block, *extra, solo[rows, models]]).astype("f")


def fit(y, c, g, prior, oof, pair, solo, seed):
    """Обучить модель корректировать оценки на случайных наборах ответов.

    Возвращаемая функция вычисляет поправки только для оплаченных ответов,
    а для остальных возвращает нули. На вход она принимает прогнозы групп,
    априорные оценки по запросу, оценки ответов, маску оплаченных вызовов,
    парные и индивидуальные признаки.
    """
    rng = np.random.default_rng(seed)
    available = np.isfinite(y)
    law = association(pair, y, g)
    q = prior[g]
    prices = mean(c, g)[g].clip(1e-6)
    training_blocks = []
    targets = []
    weights = []
    # В выборку включаем как типичные наборы оплаченных ответов, так и большие наборы.
    for size, quality_scale, cost_scale in [
        (2, 16, 0.60),
        (3, 14, 0.30),
        (4, 12, 1.1),
        (7, 10, 0.65),
        (11, 5, 0.30),
    ]:
        priority = np.where(
            available,
            quality_scale * q - cost_scale * np.log(prices) + rng.gumbel(size=q.shape),
            -1e6,
        )
        mask = (np.argsort(-priority, axis=1).argsort(1) < size) & available
        rows, models, design = signals(g, q, oof, mask, pair, law, solo)
        raw = np.nan_to_num(oof)
        probability = np.exp(7 * raw) * mask
        probability /= probability.sum(1, keepdims=True)
        residual = np.nan_to_num(y - oof)
        center = (residual * probability).sum(1)
        targets.append(residual[rows, models] - center[rows])
        weights.append(
            (0.45 + np.sqrt(probability[rows, models] * mask.sum(1)[rows]))
            / np.sqrt(mask.sum(1)[rows])
        )
        training_blocks.append(design)
    judge = LGBMRegressor(
        n_estimators=135,
        num_leaves=17,
        learning_rate=0.065,
        min_child_samples=200,
        reg_lambda=6.0,
        colsample_bytree=0.58,
        random_state=seed,
        n_jobs=3,
        force_col_wise=True,
        verbosity=-1,
    )
    judge.fit(
        np.vstack(training_blocks), np.concatenate(targets), sample_weight=np.concatenate(weights)
    )

    def score(h, q, s, mask, pair, solo):
        rows, models, design = signals(h, q, s, mask, pair, law, solo)
        correction = np.zeros_like(q)
        correction[rows, models] = judge.booster_.predict(design, num_threads=3)
        return correction

    return score
