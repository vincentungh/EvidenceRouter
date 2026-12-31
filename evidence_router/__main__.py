"""Командная строка для воспроизведения эксперимента."""

import argparse
import json
import os
from pathlib import Path


def _parser():
    parser = argparse.ArgumentParser(
        prog="python -m evidence_router",
        add_help=False,
        description="Выбор ответов моделей при ограниченном бюджете. Все расчёты выполняются локально.",
        usage="%(prog)s {run,prepare,train,route,evaluate} [параметры]",
    )
    group = parser.add_argument_group("Параметры")
    group.add_argument("-h", "--help", action="help", help="показать эту справку и выйти")
    commands = parser.add_subparsers(
        title="Команды", dest="command", required=True, metavar="КОМАНДА"
    )
    for name, detail in (
        ("run", "подготовить данные, обучить модели, выбрать ответы и проверить журнал"),
        ("prepare", "проверить архив и вычислить признаки"),
        ("train", "обучить модели оценки ответов по подготовленным данным"),
        ("route", "выбрать ответы при заданном бюджете и проверить журнал"),
        ("evaluate", "пересчитать метрики по готовому журналу"),
    ):
        sub = commands.add_parser(
            name,
            description=detail,
            help=detail,
            add_help=False,
            usage=f"python -m evidence_router {name} [параметры]",
        )
        opts = sub.add_argument_group("Параметры")
        opts.add_argument("-h", "--help", action="help", help="показать эту справку и выйти")
        opts.add_argument(
            "--cache",
            type=Path,
            default=Path("cache"),
            metavar="ПУТЬ",
            help="каталог промежуточных данных (по умолчанию cache)",
        )
        if name in {"run", "prepare"}:
            opts.add_argument(
                "--archive",
                type=Path,
                required=True,
                metavar="АРХИВ",
                help="путь к файлу bench-release.tar.gz",
            )
        if name != "prepare":
            opts.add_argument(
                "--extra",
                action="store_true",
                help="использовать пять дополнительных разбиений вместо основных",
            )
        if name in {"run", "route"}:
            from .router import DEFAULT_BUDGET

            opts.add_argument(
                "--budget",
                type=float,
                default=DEFAULT_BUDGET,
                metavar="USD",
                help="прогноз расходов на одно разбиение (по умолчанию %(default)s USD)",
            )
        if name in {"run", "route", "evaluate"}:
            opts.add_argument(
                "--out",
                type=Path,
                default=Path("results"),
                metavar="ПУТЬ",
                help="каталог журнала decisions.csv и отчёта metrics.json (по умолчанию results)",
            )
    return parser


def prepare(archive, root):
    from . import align, claims, data, ground, lexical, structure

    data.prepare(archive, root)
    for module in (structure, ground, claims, align, lexical):
        print(f"Вычисление признаков ({module.__name__})", flush=True)
        module.build(root)


def train(root, extra):
    from . import contrast, lexical, ratings

    lexical.fit(root, extra)
    ratings.calibrate(root, extra)
    contrast.fit(root, extra)


def main(argv=None):
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    from .evaluation import evaluate
    from .router import route

    args = _parser().parse_args(argv)
    if args.command in {"run", "prepare"}:
        prepare(args.archive, args.cache)
    if args.command in {"run", "train"}:
        train(args.cache, args.extra)
    if args.command in {"run", "route", "evaluate"}:
        log = args.out / "decisions.csv"
        if args.command != "evaluate":
            route(args.cache, log, args.extra, args.budget)
        report = evaluate(args.cache, log, args.extra)
        dest = args.out / "metrics.json"
        dest.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        for row in report["configs"]:
            print(
                f"{row['config']} | средний балл {row['macro_accuracy']:.2%} | "
                f"расходы {row['usd_total']:.2f} USD | вызовов на запрос {row['avg_calls']:.3f}"
            )
        print(f"Отчёт сохранён в {dest}")


if __name__ == "__main__":
    main()
