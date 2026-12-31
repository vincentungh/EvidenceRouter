"""Локальная подготовка данных из зафиксированной версии LLMRouterBench."""

from __future__ import annotations

import hashlib
import json
import random
import re
import tarfile
from multiprocessing import get_context
from pathlib import Path, PurePosixPath

import numpy as np

from .features import question, response_features

SHA256 = "b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1"
SEEDS = (42, 999, 2024, 2025, 3407)
TASKS = (
    "aime",
    "arenahard",
    "gpqa",
    "hle",
    "livecodebench",
    "livemathbench",
    "mmlupro",
    "simpleqa",
    "swe-bench",
    "tau2",
)
MODELS = (
    "claude-sonnet-4",
    "deepseek-r1-0528",
    "deepseek-v3-0324",
    "deepseek-v3.1-terminus",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "glm-4.6",
    "gpt-5",
    "gpt-5-chat",
    "intern-s1",
    "kimi-k2-0905",
    "qwen3-235b-a22b-2507",
    "qwen3-235b-a22b-thinking-2507",
)
SPLITS = {"test", "hybrid", "v1", "test_3000", "verified"}
N_PROMPTS = 12448
N_REPLIES = 161520
N_RUNS = 129


def visible(value) -> str:
    """Сохраняет только текст ассистента. Вывод инструментов и оценки исключены."""
    if isinstance(value, list):
        return "\n".join(
            turn["content"]
            for turn in value
            if isinstance(turn, dict)
            and turn.get("role") == "assistant"
            and isinstance(turn.get("content"), str)
        )
    if not isinstance(value, str) or value.startswith(
        ("Generation failed", "Processing failed", "Unexpected error")
    ):
        return ""
    return value


def prompt_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def _cache_name(task, model, split):
    if task not in TASKS or model not in MODELS or split not in SPLITS:
        raise ValueError("Недопустимое имя набора данных, модели или раздела")
    return f"{task}_{model}_{split}.jsonl"


def _stream_release(reader, cache: Path):
    """Читает JSON из архива. Пути для записи формируются из проверенных имён."""
    cache.mkdir(parents=True, exist_ok=True)
    latest = {}
    with tarfile.open(fileobj=reader, mode="r|gz", bufsize=262144) as tar:
        for item in tar:
            path = PurePosixPath(item.name)
            if not item.isfile() or path.suffix != ".json" or len(path.parts) < 3:
                continue
            if path.parts[1] not in TASKS or path.parent.name not in (
                *MODELS,
                "qwen3-235b-a22b-thinking",
            ):
                continue
            with tar.extractfile(item) as data:
                obj = json.load(data)
            task, model, split = key = obj["dataset_name"], obj["model_name"], obj["split"]
            if task not in TASKS or model not in MODELS or split not in SPLITS or obj.get("demo"):
                continue
            stamp = re.search(r"(\d{8}_\d{6})\.json$", path.name)
            version = stamp[1] if stamp else str(item.mtime)
            if key in latest and version <= latest[key]["version"]:
                continue
            name = _cache_name(*key)
            with (cache / name).open("w", encoding="utf8") as out:
                for row in obj["records"]:
                    # Сохраняем дробные баллы. Как и в исходном загрузчике, null означает ноль.
                    values = [
                        row["index"],
                        prompt_text(row.get("prompt")),
                        visible(row.get("raw_output")),
                        float(row["score"] or 0),
                        float(row["cost"]),
                    ]
                    out.write(json.dumps(values, ensure_ascii=False) + "\n")
            latest[key] = {
                "task": task,
                "model": model,
                "split": split,
                "source": item.name,
                "file": name,
                "n": len(obj["records"]),
                "version": version,
            }
            del obj
    return sorted(latest.values(), key=lambda r: r["source"])


def _check_runs(runs):
    if len(runs) != N_RUNS or sum(r["n"] for r in runs) != N_REPLIES:
        raise ValueError("В кэше не хватает файлов или записей")
    for r in runs:
        if r["file"] != _cache_name(r["task"], r["model"], r["split"]):
            raise ValueError("Неожиданное имя файла в кэше")
    if len({r["file"] for r in runs}) != len(runs):
        raise ValueError("Повторяющееся имя файла в кэше")


def prepare(archive: Path, root: Path) -> None:
    """Проверяет контрольную сумму архива до чтения файлов и строит исходные матрицы."""
    cache = root / "full-cache"
    with archive.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError("Контрольная сумма SHA-256 архива не совпадает с ожидаемой")
        f.seek(0)
        runs = _stream_release(f, cache)
    _check_runs(runs)
    (cache / "manifest.json").write_text(
        json.dumps({"sha256": SHA256, "runs": runs}, indent=2), encoding="utf8"
    )
    prepare_matrices(root)


def split_masks(tasks, indices, splits, prompts):
    """Объединяет одинаковые запросы в пределах задачи с устойчивой сортировкой по индексу."""
    groups = {}
    for i, (task, prompt) in enumerate(zip(tasks, prompts, strict=True)):
        groups.setdefault(task, {}).setdefault(prompt, []).append(i)
    keys = list(zip(tasks, splits, indices, strict=True))
    test = np.zeros((len(SEEDS), len(keys)), bool)
    train = np.zeros_like(test)
    for row, seed in enumerate(SEEDS):
        rng = random.Random(seed)
        for bucket in groups.values():
            order = sorted(bucket.values(), key=lambda g: min(indices[i] for i in g))
            rng.shuffle(order)
            for group in order[int(0.7 * len(order)) :]:
                test[row, group] = True
        # Два идентификатора встречаются с разными текстами. Если один вариант
        # попал в тест, из обучения исключаем все варианты с тем же идентификатором.
        held = {keys[i] for i in np.flatnonzero(test[row])}
        train[row] = [key not in held for key in keys]
    return train, test


def _encode_run(job):
    path, n = job
    prompts = []
    blocks = [np.empty((n, width), dtype=np.float32) for width in (61, 25, 77)]
    scores = np.empty(n)
    fees = np.empty(n)
    with path.open(encoding="utf8") as src:
        for i, line in enumerate(src):
            number, prompt, raw, score, cost = json.loads(line)
            if i >= n or not 0 <= score <= 1 or not np.isfinite(cost) or cost < 0:
                raise ValueError(f"Некорректная запись в файле {path.name}, строка {i + 1}")
            prompts.append((number, prompt))
            scores[i], fees[i] = score, cost
            for block, features in zip(blocks, response_features(prompt, raw), strict=True):
                block[i] = features
    if len(prompts) != n:
        raise ValueError(f"Файл кэша {path.name} содержит не все записи")
    return prompts, scores, fees, blocks


def prepare_matrices(root: Path) -> None:
    """Строит матрицы из проверенных файлов JSONL. Признаки вычисляются до разбиения данных."""
    cache = root / "full-cache"
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf8"))
    if manifest["sha256"] != SHA256:
        raise ValueError("Версия кэша не соответствует архиву")
    runs = sorted(manifest["runs"], key=lambda r: r["source"])
    _check_runs(runs)
    shape = (N_PROMPTS, len(MODELS))
    y = np.full(shape, np.nan)
    c = np.full(shape, np.nan)
    blocks = [np.zeros((*shape, width), dtype=np.float32) for width in (61, 25, 77)]
    lookup = {}
    tasks, indices, splits, prompts = [], [], [], []
    jobs = [(cache / run["file"], run["n"]) for run in runs]
    # Обрабатываем файлы параллельно, а объединяем в исходном порядке.
    # Поэтому очередность завершения процессов не влияет на нумерацию строк.
    with get_context("spawn").Pool(2) as workers:
        for k, (run, encoded) in enumerate(
            zip(runs, workers.imap(_encode_run, jobs), strict=True), 1
        ):
            rows, scores, fees, features = encoded
            task = run["task"]
            col = MODELS.index(run["model"])
            for r, (number, prompt) in enumerate(rows):
                key = (task, number, prompt)
                if key not in lookup:
                    lookup[key] = len(lookup)
                    tasks.append(task)
                    indices.append(number)
                    splits.append(run["split"])
                    prompts.append(prompt)
                i = lookup[key]
                if np.isfinite(y[i, col]):
                    raise ValueError(f"Повторный ответ в файле {run['file']}")
                y[i, col], c[i, col] = scores[r], fees[r]
                for block, feat in zip(blocks, features, strict=True):
                    block[i, col] = feat[r]
            if k % 20 == 0 or k == len(runs):
                print(f"Обработано файлов {k} из {len(runs)}", flush=True)
    eligible = np.isfinite(y)
    if len(lookup) != N_PROMPTS or eligible.sum() != N_REPLIES:
        raise ValueError("Количество запросов или ответов не совпадает с ожидаемым")
    train, test = split_masks(tasks, indices, splits, prompts)
    if test.sum(1).tolist() != [3738] * 5 or train.sum(1).tolist() != [
        8708,
        8710,
        8709,
        8708,
        8710,
    ]:
        raise ValueError("Размеры выборок не совпадают с ожидаемыми")
    x = np.asarray([question(q) for q in prompts], dtype=np.float32)
    fields = {
        "task": tasks,
        "index": indices,
        "train": train,
        "test": test,
        "seeds": SEEDS,
        "models": MODELS,
        "y": y,
        "c": c,
        "eligible": eligible,
    }
    (root / "matrices").mkdir(exist_ok=True)
    np.savez(root / "matrices" / "records.npz", **fields, splits=splits, x=x)
    np.savez(
        root / "matrices" / "replies.npz",
        task=tasks,
        index=indices,
        models=MODELS,
        eligible=eligible,
        reply=blocks[0],
        novelty=blocks[1],
        style=blocks[2],
    )
    with (root / "matrices" / "questions.jsonl").open("w", encoding="utf8") as f:
        for prompt in prompts:
            f.write(json.dumps(prompt, ensure_ascii=False) + "\n")
