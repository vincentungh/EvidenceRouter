"""Оценка пользы ещё одного ответа с учётом пересмотра предыдущих оценок.

При получении нового ответа алгоритм уточняет ожидаемые баллы по ковариациям
из обучающей выборки. Журнал вызовов ведёт вызывающий код. Оценку тестового
ответа можно получить только через buy() для указанных индексов строк и моделей.
"""

import numpy as np


def _estimate_law(y, oof, g, h):
    """Оценить по группам масштаб отклонений, ковариации и узлы квадратуры."""
    model_count = y.shape[1]
    bin_count = 17
    group_count = int(max(np.max(g), np.max(h))) + 1
    scales = np.zeros((group_count, model_count))
    correlations = np.zeros((group_count, model_count, model_count))
    response = np.zeros_like(correlations)
    nodes = np.zeros((group_count, model_count, bin_count))
    diag = np.arange(model_count)
    for group in np.unique(h):
        use = g == group
        if use.sum() < 10:
            use = np.ones(len(g), bool)
        estimates, grades = oof[use], y[use]
        available = np.isfinite(estimates) & np.isfinite(grades)

        def center(data, available=available):
            values = np.where(available, data, 0.0)
            return np.where(available, values - values.sum(0) / available.sum(0).clip(1), 0.0)

        residual, target = center(estimates), center(grades)
        scale = np.sqrt((residual * residual).mean(0)).clip(0.018)
        scales[group] = scale
        standardized = residual / scale
        # Сохраняем калибровку каждой модели. Чем меньше данных о связи ошибок
        # разных моделей, тем сильнее приближаем их корреляцию к нулю.
        correlation = standardized.T @ standardized / len(standardized)
        covariance = target.T @ standardized / len(standardized)
        shrink = len(standardized) / (len(standardized) + 145.0)
        correlations[group] = shrink * correlation
        correlations[group, diag, diag] = 1.0
        response[group] = shrink * (
            scale[:, None] * correlation + 0.56 * (covariance - scale[:, None] * correlation)
        )
        response[group, diag, diag] = scale + 0.32 * shrink * (np.diag(covariance) - scale).clip(
            -0.5 * scale, 0.5 * scale
        )
        # Сохраняем асимметрию распределения оценок, особенно при средней
        # точности, близкой к нулю или единице. На шаге Беллмана вычисляем
        # интеграл приближённо по средним значениям в равновероятных интервалах.
        samples = np.array_split(np.sort(standardized, axis=0), min(bin_count, len(standardized)))
        if len(samples) == bin_count:
            centroids = np.array([b.mean(0) for b in samples]).T
        else:
            centroids = np.quantile(
                standardized, (np.arange(bin_count) + 0.5) / bin_count, axis=0
            ).T
        centroids -= centroids.mean(axis=1, keepdims=True)
        nodes[group] = centroids / centroids.std(axis=1, keepdims=True).clip(0.85)
    return scales, correlations, response, nodes


def _rollout(q, p, weights, h, valid, buy, law, budget, price, simulate=False):
    """Смоделировать расходы или оплатить вызовы при заданном начальном штрафе за стоимость.

    Расходы ограничиваются по прогнозу цен. Если бюджета не хватает даже
    на один ответ для каждого запроса, приоритет остаётся за охватом всех
    запросов. Если после прохода остались средства, можно снизить штраф
    и вернуться к выбору модели.
    """
    scales, correlations, response, nodes = law
    batch_size, model_count = q.shape
    prior = np.where(valid, q, 0.5)
    fees = np.where(valid, p, 0.0).clip(1e-8)
    # Отслеживаем условные ковариации наблюдений между собой и с баллами.
    # Обе матрицы обновляем поправкой ранга один по формуле дополнения Шура.
    observation_cov, grade_cov = correlations[h], response[h]
    quality = prior.copy()
    expected = np.zeros_like(quality)
    bought = np.zeros_like(valid)
    active = np.arange(batch_size)
    total = 0.0
    steps = 0
    while len(active):
        indices = active
        local_rows = np.arange(len(indices))
        now = quality[indices].clip(0.0, 1.0)
        owned = bought[indices]
        pending = valid[indices] & ~owned
        charge = price * fees[indices] / weights[indices, None].clip(1e-4)
        signal_scale = np.sqrt(np.diagonal(observation_cov[indices], axis1=1, axis2=2).clip(0.03))
        loading = grade_cov[indices] / signal_scale[:, None, :]
        # После нового вызова можно выбрать его ответ или вернуться к уже
        # оплаченному. У запасного варианта вычитаем из прогноза штраф
        # за предстоящий вызов. Для оценки верхней огибающей берём трёх
        # лидеров и лучший из оплаченных ответов.
        value = np.where(valid[indices], now - np.where(owned, 0.0, charge), -1e20)
        leaders = np.argsort(-value, axis=1)[:, :3]
        # Сохраняем правило исходного эксперимента. До первого вызова
        # в сравнении участвует и столбец 0 с учётом цены и доступности.
        # Поэтому порядок столбцов MODELS влияет на воспроизводимость.
        incumbent = np.where(owned.any(1), np.where(owned, now, -1e20).argmax(1), 0)
        current = np.where(owned, now, -1e20).max(1)
        signals = nodes[h[indices]]
        slope = np.diagonal(loading, axis1=1, axis2=2)
        envelope = now[:, :, None] + slope[:, :, None] * signals
        for other in [*leaders.T, incumbent]:
            coefficient = loading[local_rows, other]
            # Для самого кандидата эта прямая лежит не выше рассчитанной ранее
            # прямой без штрафа, даже до учёта стоимости пробного вызова.
            line = value[local_rows, other, None, None] + coefficient[:, :, None] * signals
            np.maximum(envelope, line, out=envelope)
        net = envelope.mean(2) - charge
        net = np.where(pending, net, -1e20)
        j = net.argmax(1)
        gain = net[local_rows, j] - current
        take = (gain > 1e-8) & pending.any(1)
        if not take.any():
            if simulate or total >= budget * 0.995 or steps >= model_count + 6:
                break
            price *= 0.60
            steps += 1
            active = np.flatnonzero((valid & ~bought).any(1))
            continue
        i, j = indices[take], j[take]
        bill = fees[i, j]
        if not simulate and bill.sum() + total > budget:
            if not bought.any():
                if price < 1e6:
                    price *= 1.45
                    continue
                j = np.where(valid[i], fees[i], np.inf).argmin(1)
                bill = fees[i, j]
            else:
                # До получения ответов используем прогноз стоимости.
                priority = np.argsort(-(gain[take] * weights[i]) / bill)
                keep = priority[np.cumsum(bill[priority]) <= budget - total]
                if not len(keep):
                    break
                i, j, bill = i[keep], j[keep], bill[keep]
        total += bill.sum()
        if simulate and total > budget:
            return total
        assert not bought[i, j].any() and valid[i, j].all()
        observed = np.asarray(buy(i, j), float)
        bought[i, j] = True
        variance = observation_cov[i, j, j].clip(0.03)
        observed_cov = observation_cov[i, j, :]
        grade_loading = grade_cov[i, :, j]
        surprise = (observed - prior[i, j]) / scales[h[i], j] - expected[i, j]
        update = surprise / variance
        quality[i] += grade_loading * update[:, None]
        expected[i] += observed_cov * update[:, None]
        observation_cov[i] -= (
            observed_cov[:, :, None] * (observed_cov / variance[:, None])[:, None, :]
        )
        grade_cov[i] -= grade_loading[:, :, None] * (observed_cov / variance[:, None])[:, None, :]
        steps += 1
        if not simulate and total >= budget * 0.999:
            break
        active = i[(valid[i] & ~bought[i]).any(1)]
        if not len(active) and not simulate and total < budget * 0.995 and steps < model_count + 6:
            price *= 0.60
            active = np.flatnonzero((valid & ~bought).any(1))
    if simulate:
        return total
    assert bought.any(1).all()
    return np.where(bought, quality, -np.inf).argmax(1)


def policy(y, c, g, oof, q, p, weights, h, valid, buy, budget, seed):
    """Вернуть для каждого запроса индекс одной из уже вызванных моделей.

    В обучающих массивах y (баллы), c (стоимость), g (метки групп) и oof
    (оценки на отложенных блоках) строки идут в одном порядке.
    Для каждого запроса q и p задают прогнозы качества и стоимости по моделям,
    weights — относительную полезность, h — прогноз группы, а valid — маску
    доступных моделей. Функция buy(rows, models) регистрирует вызовы и возвращает
    по одной оценке на каждую пару индексов. Параметр budget ограничивает
    суммарные прогнозируемые расходы на всю партию запросов.
    """
    y, oof, q, p, weights = (np.asarray(x, float) for x in (y, oof, q, p, weights))
    g, h = np.asarray(g, int), np.asarray(h, int)
    weights = weights.ravel()
    rng = np.random.default_rng(int(seed))
    law = _estimate_law(y, oof, g, h)
    # Для калибровки бюджета берём примеры из обучающей выборки, сохраняя
    # зависимости между ответами моделей. Тестовые ответы при этом не запрашиваем.
    sample = rng.choice(len(q), min(700, len(q)), replace=False)
    group = h[sample]
    synthetic = np.zeros_like(q[sample])
    for group_id in np.unique(group):
        subset = group == group_id
        pool = oof[g == group_id]
        if not len(pool):
            pool = oof
        mean = np.nansum(pool, axis=0) / np.isfinite(pool).sum(0).clip(1)
        centered = pool[rng.integers(len(pool), size=subset.sum())] - mean
        synthetic[subset] = (q[sample[subset]] + np.nan_to_num(centered)).clip(0.0, 1.0)
    target = budget * len(sample) / len(q)
    lower, upper = 1e-3, 1e3
    for _ in range(10):
        price = np.sqrt(lower * upper)
        spent = _rollout(
            q[sample],
            p[sample],
            weights[sample],
            group,
            valid[sample],
            lambda i, j: synthetic[i, j],
            law,
            target,
            price,
            True,
        )
        if spent > target:
            lower = price
        else:
            upper = price
    return _rollout(q, p, weights, h, valid, buy, law, budget, upper)
