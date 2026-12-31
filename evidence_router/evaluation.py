"""Независимый пересчёт оценок и стоимости по журналу вызовов.

Для проверки нужны только матрицы исходных данных и журнал решений.
Пересчёт подтверждает результаты записанных вызовов. Он не проверяет
обучение маршрутизатора и источник сведений, повлиявших на решения.
"""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from .common import samples

_FIELDS = ("seed", "dataset", "index", "model", "split", "config", "calls")
_METRICS = ("macro_accuracy", "usd_total", "avg_calls")


def _load(path):
    """Проверить согласованность исходных оценок, цен и доступных моделей."""
    keys = ("task", "splits", "index", "models", "y", "c", "eligible", "seeds", "train", "test")
    try:
        with np.load(path, allow_pickle=False) as archive:
            data = {name: archive[name] for name in keys}
    except (OSError, KeyError, ValueError, EOFError) as exc:
        raise ValueError(f"Не удалось прочитать исходные матрицы из файла {path}") from exc
    models = data["models"].tolist()
    scores, costs, eligible = data["y"], data["c"], data["eligible"]
    n = len(data["task"])
    if not models or len(set(models)) != len(models):
        raise ValueError("Список моделей пуст или содержит повторяющиеся имена")
    if any(data[key].shape != (n,) for key in ("task", "splits", "index")):
        raise ValueError("Нарушено соответствие идентификаторов вопросов")
    if (
        scores.shape != costs.shape
        or scores.shape != eligible.shape
        or scores.shape != (n, len(models))
    ):
        raise ValueError("Размеры матриц не согласованы с числом вопросов и моделей")
    if eligible.dtype != bool or not eligible.any(axis=1).all():
        raise ValueError("Некорректная маска доступных моделей")
    if not np.array_equal(eligible, np.isfinite(scores)) or not np.array_equal(
        eligible, np.isfinite(costs)
    ):
        raise ValueError("Маска доступности расходится с оценками или ценами")
    if not np.isin(scores[eligible], (0, 0.5, 1)).all() or (costs[eligible] < 0).any():
        raise ValueError("Недопустимая оценка или отрицательная стоимость вызова")
    if len(data["seeds"]) != 5 or any(
        data[key].shape != (5, n) or data[key].dtype != bool for key in ("train", "test")
    ):
        raise ValueError("Ожидались маски пяти разбиений выборки")
    return data


def _test_index(data, more):
    """Сохранить все варианты вопроса с одним исходным номером."""
    keys = list(
        zip(data["task"].tolist(), data["splits"].tolist(), data["index"].tolist(), strict=True)
    )
    expected = {}
    lookup = defaultdict(list)
    for seed, train, test in samples(data, more):
        seed = int(seed)
        rows = set(map(int, test))
        if seed in expected or not rows or len(rows) != len(test):
            raise ValueError(f"Некорректный список тестовых вопросов для разбиения {seed}")
        held_keys = {keys[i] for i in rows}
        if any(keys[i] in held_keys for i in train):
            raise ValueError(f"Обучающие и тестовые вопросы пересекаются в разбиении {seed}")
        expected[seed] = rows
        for i in rows:
            lookup[(seed, *keys[i])].append(i)
    if len(expected) != 5:
        raise ValueError("Требуются пять различных разбиений выборки")
    return expected, lookup


def _parse(row, columns):
    """Разобрать одну строку и проверить неизбыточность списка вызовов."""
    if None in row or any(not row[key] or not row[key].strip() for key in _FIELDS):
        raise ValueError("Лишнее или пустое поле")
    for key in ("seed", "index"):
        if not row[key].isascii() or not row[key].isdecimal():
            raise ValueError(f"В поле {key} требуется неотрицательное целое число")
    try:
        calls = json.loads(row["calls"])
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Не удалось разобрать список вызовов в формате JSON") from exc
    if not isinstance(calls, list) or not calls or not all(isinstance(m, str) and m for m in calls):
        raise ValueError("Требуется непустой массив имён вызванных моделей")
    if len(calls) != len(set(calls)):
        raise ValueError("Одна модель вызвана несколько раз для одного вопроса")
    if row["model"] not in calls:
        raise ValueError("Итоговая модель отсутствует в списке вызовов")
    for name in calls:
        if name not in columns:
            raise ValueError(f"Неизвестная модель «{name}»")
    key = (int(row["seed"]), row["dataset"], row["split"], int(row["index"]))
    return key, columns[row["model"]], [columns[m] for m in calls]


def _replay(log, data, lookup):
    """Учесть оценку выбранного ответа и стоимость каждого вызова ровно один раз."""
    columns = {model: i for i, model in enumerate(data["models"].tolist())}
    recorded = defaultdict(lambda: defaultdict(dict))
    eligible = data["eligible"]
    with log.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if sorted(reader.fieldnames or ()) != sorted(_FIELDS):
            raise ValueError("Ожидались поля журнала " + ", ".join(_FIELDS))
        for row in reader:
            try:
                key, final, calls = _parse(row, columns)
                # У двух версий с одним номером наборы моделей не пересекаются.
                # Итоговая модель определяет, к какой версии относится запись.
                matches = [i for i in lookup.get(key, ()) if eligible[i, final]]
                if len(matches) != 1:
                    raise ValueError(
                        "Нельзя однозначно определить тестовый вопрос по итоговой модели"
                    )
                index = matches[0]
                if not eligible[index, calls].all():
                    raise ValueError("Вызвана недоступная для этого варианта вопроса модель")
                decisions = recorded[row["config"]][key[0]]
                if index in decisions:
                    raise ValueError("Повторное решение для одного тестового вопроса")
                cost = math.fsum(data["c"][index, calls])
                decisions[index] = (float(data["y"][index, final]), cost, len(calls))
            except ValueError as exc:
                raise ValueError(f"Строка {reader.line_num} журнала. {exc}") from exc
    if not recorded:
        raise ValueError("Журнал не содержит решений")
    return recorded


def _summarize(config, recorded, expected, tasks):
    """Усреднить оценки по наборам задач, затем усреднить показатели по разбиениям."""
    splits = []
    for seed, required in expected.items():
        results = recorded.get(seed, {})
        missing = required.difference(results)
        if missing:
            raise ValueError(
                f"Конфигурация «{config}», разбиение {seed}. Пропущено вопросов: {len(missing)}"
            )
        scores = defaultdict(list)
        for index, (score, _, _) in results.items():
            scores[tasks[index]].append(score)
        per_task = {task: fmean(scores[task]) for task in sorted(scores)}
        calls = sum(count for _, _, count in results.values())
        splits.append(
            {
                "seed": seed,
                "queries": len(results),
                "macro_accuracy": fmean(per_task.values()),
                "usd_total": math.fsum(cost for _, cost, _ in results.values()),
                "avg_calls": calls / len(results),
                "total_calls": calls,
                "tasks": per_task,
            }
        )
    means = {metric: fmean(split[metric] for split in splits) for metric in _METRICS}
    return {"config": config, **means, "seeds": splits}


def evaluate(root: Path, log: Path, more=False) -> dict:
    """Проверить журнал CSV на пяти основных или пяти дополнительных разбиениях.

    Каждая конфигурация должна ровно один раз покрывать каждый тестовый вопрос.
    Точность указана в долях единицы. Стоимость в долларах США усреднена
    по разбиениям, а число вызовов рассчитано на один вопрос. Результат
    можно записать в JSON без преобразования типов.
    """
    data = _load(root / "matrices" / "records.npz")
    expected, lookup = _test_index(data, more)
    try:
        records = _replay(log, data, lookup)
    except (OSError, csv.Error, UnicodeError) as exc:
        raise ValueError(f"Не удалось прочитать журнал CSV из файла {log}") from exc
    tasks = data["task"].tolist()
    configs = [_summarize(name, by_seed, expected, tasks) for name, by_seed in records.items()]
    return {"configs": configs, "decision_count": sum(map(len, expected.values())) * len(configs)}
