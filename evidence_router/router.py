"""Выбор вызовов и итогового ответа в пакетной симуляции."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .common import new_log, record, samples
from .judge import fit, purchase, training_information

DEFAULT_BUDGET = 189.0


def _blend(base, contrast):
    return 0.62 * base + 0.38 * contrast


class Panel:
    """В журнал попадает каждый вызов, включая ответы, которые не победили."""

    def __init__(self, valid, base, contrast):
        self.valid = valid
        self.calls = [[] for _ in valid]
        self.mask = np.zeros_like(valid)
        self.scores = np.zeros_like(base)
        self.delta = np.zeros_like(base)
        self._base = base
        self._contrast = contrast

    def buy(self, rows, models):
        if (
            not self.valid[rows, models].all()
            or self.mask[rows, models].any()
            or len(set(zip(rows, models, strict=True))) != len(rows)
        ):
            raise ValueError("Модель недоступна или её уже вызывали")
        for row, model in zip(rows, models, strict=True):
            self.calls[row].append(int(model))
        self.mask[rows, models] = True
        base = self._base[rows, models]
        contrast = self._contrast[rows, models]
        self.delta[rows, models] = contrast - base
        values = _blend(base, contrast)
        self.scores[rows, models] = values
        return values

    def rerank(self, judge, groups, prior, pair, traits, test):
        """Сравниваем только те пары, у которых оплачены оба ответа."""
        mask = self.mask
        if not mask.any(axis=1).all():
            raise ValueError("Не для каждого запроса получен ответ")
        rows, left, right = np.where(mask[:, :, None] & mask[:, None, :])
        signals = np.zeros((*mask.shape, mask.shape[1], pair.shape[3]), np.float32)
        signals[rows, left, right] = pair[test[rows], left, right]
        reason = np.zeros((*mask.shape, traits.shape[2] + 1), np.float32)
        rows, models = np.where(mask)
        reason[rows, models, :-1] = traits[test[rows], models]
        reason[rows, models, -1] = self.delta[rows, models]
        change = judge(groups, prior, self.scores, mask, signals, reason)
        return np.where(mask, self.scores + 0.86 * change, -np.inf).argmax(1)


def route(root: Path, out: Path, more=False, budget=DEFAULT_BUDGET):
    """Распределяем прогнозный бюджет между запросами одного разбиения."""
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("Бюджет должен быть конечным положительным числом")
    out.parent.mkdir(parents=True, exist_ok=True)
    # При прерванном расчёте сохраняем предыдущий полный журнал.
    with TemporaryDirectory(dir=out.parent) as directory:
        pending = Path(directory) / out.name
        _write_decisions(root, pending, more, budget)
        pending.replace(out)


def _write_decisions(root, out, more, budget):
    folder = root / "verifier"
    with np.load(root / "matrices" / "records.npz") as records:
        d = dict(records)
    with np.load(folder / "claims.npz") as claims:
        pair = np.concatenate([claims["pair"], np.load(folder / "align.npy")], 3)
        traits = np.concatenate(
            [
                np.load(folder / "ground.npy"),
                claims["solo"][:, :, :6],
                np.load(folder / "structure.npy")[
                    :, :, [5, 6, 8, 9, 10, 12, 17, 20, 22, 23, 27, 32]
                ],
            ],
            2,
        )
    name = "contest-full" if budget == DEFAULT_BUDGET else f"budget-{budget:g}"
    with out.open("w", encoding="utf8", newline="") as f:
        log = new_log(f)
        for seed, tr, te in samples(d, more):
            with np.load(folder / f"rating{seed}.npz") as archive:
                pack = dict(archive)
            with np.load(folder / f"contrast{seed}.npz") as archive:
                odds = dict(archive)
            if not (np.array_equal(pack["tr"], tr) and np.array_equal(pack["te"], te)):
                raise ValueError("Разбиения в кеше и наборе данных не совпадают")
            q, p, weights, h, g, prior, oof = [
                pack[k] for k in ("q", "p", "weights", "h", "g", "prior", "oof")
            ]
            y, c, valid = d["y"][tr], d["c"][tr], d["eligible"][te]
            minimum = np.where(valid, p, np.inf).min(axis=1).sum()
            if minimum > budget:
                raise ValueError(f"Для одного вызова на запрос нужно как минимум {minimum:.4f} USD")
            train = _blend(oof, odds["oof"])
            sole = np.concatenate([traits[tr], np.nan_to_num((odds["oof"] - oof)[..., None])], 2)
            judge = fit(y, c, g, prior, train, pair[tr], sole, seed + 21)
            info = training_information(g, y, pair[tr])
            panel = Panel(valid, pack["cache"], odds["cache"])
            purchase(
                budget,
                y,
                c,
                g,
                train,
                q,
                p,
                weights,
                h,
                valid,
                panel.buy,
                panel.mask,
                panel.scores,
                budget,
                seed,
                info,
            )
            pick = panel.rerank(judge, h, q, pair, traits, te)
            record(d, log, seed, name, te, panel.calls, pick)
            f.flush()
            print(
                f"Разбиение {seed}, вызовов {panel.mask.sum()}, прогноз расходов {p[panel.mask].sum():.2f} USD",
                flush=True,
            )
