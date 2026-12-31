"""Кодирование итогового вывода без обучения и доступа к скрытым оценкам.

Признаки solo[i,j] доступны после оплаты вызова j, а pair[i,j,k] — после
оплаты обоих вызовов j и k. Ответы в кеше сопоставляются по тексту запроса.
Метки задач при расчёте признаков не используются.
"""

import json
import math
import re
import unicodedata
from pathlib import Path
from typing import NamedTuple

import numpy as np

SOLO = (
    "confidence",
    "has_confidence",
    "refusal",
    "hedge",
    "self_correction",
    "negation",
    "signed_yes_no",
    "has_answer_marker",
    "has_box",
    "is_choice",
    "has_numeric",
    "number_count_log",
    "content_length_log",
    "word_count_log",
    "question_overlap",
    "missing",
    "ends_abruptly",
    "assertive",
)
PAIR = (
    "agreement",
    "exact",
    "choice_signed",
    "numeric_signed",
    "word_dice",
    "word_inclusion",
    "trigram_dice",
    "polarity_conflict",
)
FLAGS = re.IGNORECASE
CONF = re.compile(
    r"\b(?:confidence|certainty|probability)(?: level| score)?(?:\s*(?:is|of|=|:))?[\s*$~]*([01]?\d?\d(?:\.\d+)?)\s*(%|/100)?",
    FLAGS,
)
ANSWER = re.compile(
    r"(?:^|\n)\s*(?:#+\s*)?\**(?:the\s+)?(?:final\s+|correct\s+|short\s+)?(?:answer|result|choice|option|conclusion)\**\s*(?:is\b|[：:=])\s*\**",
    FLAGS,
)
CHOICE = re.compile(r"^(?:(?:option|choice)\s*)?[\(\[\{]?\s*([A-J])(?:\s*[\]\)\}\.:,;\-]|\s*$)")
NUMBER = re.compile(
    r"(?<![\w.])([-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?)(?:\s*/\s*(\d+(?:\.\d+)?))?\s*(%?)",
    FLAGS,
)
REFUSE = re.compile(
    r"\b(?:i (?:do not|don't|cannot|can.t|am unable|am not able|couldn.t|could not)|not (?:able|enough|available|provided|possible)|unable to|unknown|no (?:reliable|definitive|access)|insufficient|cannot (?:find|determine|verify)|sorry|apologize|lack of information)\b",
    FLAGS,
)
HEDGE = re.compile(
    r"\b(?:likely|maybe|possibly|perhaps|might|could be|not sure|uncertain|unsure|guess|probably|unclear|seems|appears|plausible|ambiguous|doubt|assum\w*)\b",
    FLAGS,
)
CORRECTION = re.compile(
    r"\b(?:wait|correction|recheck|recalculate|on second thought|actually|mistaken|i was wrong|instead|contradiction|reconsider)\b",
    FLAGS,
)
CERTAIN = re.compile(
    r"\b(?:definitely|certainly|clearly|indeed|confident|verified|certain|exactly|confirmed|therefore|must be)\b",
    FLAGS,
)
NEG = re.compile(r"\b(?:no|not|never|none|cannot|without|false|impossible|incorrect|n.t)\b", FLAGS)
SKIP = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "to",
    "for",
    "of",
    "in",
    "from",
    "by",
    "with",
    "as",
    "than",
    "was",
    "is",
    "were",
    "are",
    "be",
    "been",
    "being",
    "that",
    "this",
    "at",
    "on",
    "it",
    "he",
    "she",
    "has",
    "had",
    "have",
    "which",
    "who",
    "what",
    "where",
    "when",
    "how",
    "why",
    "answer",
    "final",
    "result",
    "correct",
    "therefore",
    "so",
    "hence",
    "thus",
    "we",
    "i",
    "my",
    "would",
    "can",
    "could",
    "found",
    "given",
    "value",
    "equals",
    "option",
    "choice",
    "called",
    "named",
}
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
MONTHS = {
    k: num
    for num, month in enumerate(
        [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ],
        1,
    )
    for k in [month, month[:3]]
}
COUNT = {
    k: str(i)
    for i, k in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty",
        ]
    )
}
FRAC = re.compile(r"\\[td]?frac\s*\{([+-]?\d+)\}\s*\{(\d+)\}")
SYMBOLS = str.maketrans(
    {"−": "-", "–": "-", "’": "'", "⁄": "/", "*": "", "\x60": "", "$": "", "~": " "}
)


class Claim(NamedTuple):
    exact: str
    choice: str
    nums: frozenset
    words: frozenset
    grams: frozenset
    sign: int
    neg: bool
    skip: bool


def words(s):
    return frozenset(WORDS.findall(s.lower())) - SKIP


def extract_box(text):
    i = text.rfind("\\boxed{")
    if i < 0:
        return ""
    j = i + 7
    depth = 1
    for k in range(j, len(text)):
        depth += (text[k] == "{") - (text[k] == "}")
        if depth == 0:
            return text[j:k]
    return ""


def numeric(t):
    out = set()
    for m in NUMBER.finditer(t):
        try:
            a = float(m[1]) / float(m[2] or 1) / (100 if m[3] else 1)
            if math.isfinite(a):
                out.add(format(a, ".7g"))
        except (OverflowError, ValueError, ZeroDivisionError):
            continue
    return frozenset(out)


def extract(qwords, text):
    s = unicodedata.normalize("NFKC", text[-1100:]).translate(SYMBOLS).strip()
    conf = list(CONF.finditer(s))
    pc = -1.0
    if conf:
        m = conf[-1]
        raw = float(m[1])
        pc = min(1.0, raw / (100 if m[2] or raw > 1 else 1))
        if len(s) - m.end() < 80:
            s = s[: m.start()].strip()
    mark = list(ANSWER.finditer(s))
    box = extract_box(s)
    if box:
        f = box
    elif mark and s[mark[-1].end() :].strip():
        f = s[mark[-1].end() :].strip().split("\n", 1)[0]
    elif len(s) <= 420:
        f = s.split("\n", 1)[0]
    else:
        f = s.split("\n")[-1]
        if len(f) > 300:
            f = f[-300:].rsplit(". ", 1)[-1]
    f = re.sub(r"\\(?:text|mathrm|mathbf|textbf|left|right|displaystyle)\s*", "", f)
    f = FRAC.sub(r"\1/\2", f).strip(" \n\t#:\"'.{}")[:250]
    pick = CHOICE.match(f)
    choice = pick[1] if pick else ""
    t = f.lower().replace("\\,", " ").replace("\\%", "%")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    t = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", t)
    t = re.sub(r"(?<=\d)\s*[x×]\s*10\^\{?([-+]?\d+)\}?", r"e\1", t)
    t = COUNT.get(t, t)
    tokens = words(t)
    keep = tokens - qwords
    keep = keep or tokens
    nums = numeric(t) | {str(MONTHS[x]) for x in tokens if x in MONTHS}
    exact = re.sub(r"\s+", " ", t.strip())
    dense = " ".join(sorted(keep))[:130]
    grams = frozenset(dense[k : k + 3] for k in range(len(dense) - 2))
    sign = (
        1
        if re.match(r"^(?:yes|true|correct)\b", t)
        else -1
        if re.match(r"^(?:no|false|incorrect)\b", t)
        else 0
    )
    refuse = bool(REFUSE.search(s[:300]) or REFUSE.search(s[-300:]))
    neg = bool(NEG.search(t))
    skip = not exact or (refuse and not mark and not box and not choice)
    solo = [
        pc,
        pc >= 0,
        refuse,
        bool(HEDGE.search(s)),
        bool(CORRECTION.search(s)),
        neg,
        sign,
        bool(mark),
        bool(box),
        bool(choice),
        bool(nums),
        math.log1p(len(nums)),
        math.log1p(len(t)),
        math.log1p(len(tokens)),
        len(tokens & qwords) / max(1, len(tokens)),
        not exact,
        s.endswith((",", ":", ";", "-", "(", "[", "{", "=", "\\")),
        bool(CERTAIN.search(s)),
    ]
    return Claim(exact, choice, nums, keep, grams, sign, neg, skip), solo


def compare(a, b):
    if a.skip or b.skip:
        return (0.0,) * 8
    exact = int(a.exact == b.exact)
    choice = (1 if a.choice == b.choice else -1) if a.choice and b.choice else 0
    num = 0
    if a.nums and b.nums:
        common = len(a.nums & b.nums)
        num = (2 * common / (len(a.nums) + len(b.nums))) if common else -1
    same = len(a.words & b.words)
    dice = 2 * same / max(1, len(a.words) + len(b.words))
    inc = same / max(1, min(len(a.words), len(b.words)))
    tri = 2 * len(a.grams & b.grams) / max(1, len(a.grams) + len(b.grams))
    neg = int(a.sign * b.sign < 0 or (a.neg != b.neg and dice >= 0.4))
    if choice:
        score = choice
    elif neg:
        score = -1
    elif exact:
        score = 1
    else:
        score = max(dice, 0.66 * dice + 0.34 * inc, tri, a.sign * b.sign)
        if num:
            score = (
                min(score, num)
                if num < 0
                else max(score, num * (1 if max(len(a.words), len(b.words)) <= 3 else 0.65))
            )
    return (score, exact, choice, num, dice, inc, tri, neg)


def build(root: Path):
    """Сохранить признаки в verifier/claims.npz в порядке строк матрицы данных."""
    root = Path(root)
    data = np.load(root / "matrices" / "records.npz", allow_pickle=False)
    with (root / "matrices" / "questions.jsonl").open(encoding="utf8") as stream:
        rows = {json.loads(q): i for i, q in enumerate(stream)}
    models = data["models"].tolist()
    n, m = data["eligible"].shape
    assert len(rows) == n
    tails = [[None] * m for _ in range(n)]
    cache = root / "full-cache"
    for run in json.loads((cache / "manifest.json").read_text(encoding="utf8"))["runs"]:
        file = cache / run["file"]
        j = models.index(run["model"])
        with file.open(encoding="utf8") as stream:
            for line in stream:
                _, q, a = json.loads(line)[:3]
                assert isinstance(a, str)
                i = rows[q]
                assert tails[i][j] is None
                tails[i][j] = a[-1400:].rsplit("</think>", 1)[-1].strip()[-1100:]
    print("Все ответы сопоставлены с запросами", flush=True)
    solo = np.zeros((n, m, len(SOLO)), np.float32)
    pair = np.zeros((n, m, m, len(PAIR)), np.float32)
    allowed = data["eligible"]
    for q, i in rows.items():
        qw = words(q[:1200] + " " + q[-1200:])
        claims = {}
        for j, a in enumerate(tails[i]):
            assert (a is not None) == allowed[i, j]
            if a is None:
                continue
            c, solo[i, j] = extract(qw, a)
            for k, other in claims.items():
                pair[i, j, k] = pair[i, k, j] = compare(c, other)
            claims[j] = c
        tails[i] = None
        if i % 3000 == 0:
            print("Закодировано строк", i, flush=True)
    assert np.isfinite(solo).all() and np.isfinite(pair).all()
    dst = root / "verifier"
    dst.mkdir(exist_ok=True)
    np.savez(dst / "claims.npz", solo=solo, pair=pair)
    print(solo.shape, pair.shape, flush=True)
