"""Элемент [i,A,B] показывает, насколько ответ B подтверждает вывод из ответа A.

Читать признаки пары можно только после оплаты обоих ответов. Для их расчёта
не нужны статистика обучающей выборки, названия задач, идентификаторы моделей
или оценки ответов.
"""

import json
import re
import unicodedata
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

import numpy as np

FIELDS = (
    "core_support",
    "entity_support",
    "numeric_support",
    "phrase_support",
    "novel_overlap",
    "negated_support",
    "entity_conflict",
    "numeric_conflict",
)
SKIP = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "nor",
        "if",
        "therethen",
        "though",
        "so",
        "also",
        "with",
        "as",
        "for",
        "in",
        "from",
        "on",
        "that",
        "this",
        "which",
        "what",
        "who",
        "whom",
        "when",
        "how",
        "where",
        "why",
        "did",
        "do",
        "does",
        "have",
        "had",
        "has",
        "into",
        "of",
        "by",
        "at",
        "to",
        "up",
        "all",
        "its",
        "he",
        "him",
        "his",
        "her",
        "she",
        "it",
        "they",
        "them",
        "their",
        "we",
        "is",
        "are",
        "were",
        "was",
        "be",
        "been",
        "being",
        "is",
        "could",
        "can",
        "would",
        "should",
        "will",
        "may",
        "might",
        "must",
        "my",
        "i",
        "you",
        "your",
        "me",
        "us",
        "our",
        "his",
        "out",
        "there",
        "here",
        "one",
        "two",
        "other",
        "than",
        "then",
        "will",
        "work",
        "correct",
        "answer",
        "result",
        "final",
        "option",
        "choice",
        "response",
        "solution",
        "choices",
        "confidence",
        "question",
        "value",
        "given",
        "first",
        "last",
        "name",
        "called",
        "like",
        "such",
        "following",
        "only",
        "based",
        "found",
        "solve",
        "let",
        "lets",
        "therefore",
        "thus",
        "however",
        "possible",
        "note",
        "likely",
        "according",
        "known",
        "information",
        "new",
        "data",
        "find",
        "know",
        "knowing",
        "known",
        "exactly",
        "explanation",
        "using",
        "see",
        "would",
        "think",
        "look",
        "years",
        "year",
        "named",
        "need",
        "time",
        "make",
        "since",
        "because",
        "during",
        "through",
        "about",
        "above",
        "most",
        "number",
        "under",
        "should",
        "total",
        "same",
        "means",
        "more",
        "next",
        "steps",
        "way",
        "result",
        "each",
        "simply",
        "something",
        "no",
        "not",
        "never",
        "none",
        "without",
        "except",
        "cannot",
        "unable",
        "unsure",
        "unknown",
        "insufficient",
        "available",
        "any",
        "very",
        "true",
        "false",
        "right",
        "wrong",
        "explanation",
        "example",
        "hence",
        "text",
        "mathrm",
        "frac",
        "boxed",
        "times",
        "begin",
        "end",
        "left",
        "right",
        "quad",
        "empty",
        "represents",
        "input",
        "output",
        "code",
        "def",
        "print",
        "return",
        "import",
        "class",
        "elif",
        "else",
        "while",
        "function",
        "file",
        "self",
        "true",
        "false",
        "python",
        "line",
        "diff",
        "git",
        "gitindex",
        "patch",
        "read",
        "write",
        "assert",
        "pass",
        "yes",
        "some",
        "add",
        "change",
        "user",
        "assistant",
        "message",
        "etc",
        "sorry",
        "sure",
        "another",
        "fact",
        "answer",
        "fact",
        "am",
        "provide",
        "clarify",
        "verified",
        "confirm",
        "understand",
        "help",
        "need",
        "step",
        "approach",
        "complex",
        "calculate",
        "consider",
        "actually",
        "indicate",
        "gives",
        "really",
        "did",
        "these",
        "those",
        "after",
        "before",
        "exact",
        "see",
        "any",
        "back",
        "different",
        "many",
        "well",
        "say",
        "possible",
        "reliable",
        "sources",
        "specific",
        "best",
        "fact",
        "answer",
        "fact",
    ]
)
NEG = {
    "not",
    "no",
    "never",
    "without",
    "except",
    "neither",
    "cannot",
    "incorrect",
    "wrong",
    "false",
    "rather",
}
MONTH = {
    k: str(i)
    for i, name in enumerate(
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
    for k in (name, name[:3])
}
MONTH["sept"] = "9"
NUM = {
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
TOKEN = re.compile(r"[+-]?\d+(?:\.\d+)?%?|[^\W\d_]+|[.!?;。\n]")
MARK = re.compile(
    r"(?:^|\n)[\s#*\-]*(?:the\s+)?(?:final\s+|correct\s+|short\s+)?(?:answer|conclusion|result|choice)\**\s*(?:is\b|[：:=])\s*\**",
    re.IGNORECASE,
)
CAUTION = re.compile(
    r"(?i)\b(?:i (?:don.t|do not) know|i (?:cannot|can.t|couldn.t) (?:verify|find|determine|confirm)|insufficient information|unable to (?:determine|verify)|no reliable)\b"
)
STRIP = re.compile(r"[\u0300-\u036f]")
CONF = re.compile(r"(?i)\bconfidence[\s*:=-]*(?:level[\s*:=-]*)?\d{1,3}(?:\.\d+)?\s*%?")
DATE = re.compile(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b")
ACRO = re.compile(r"\b(?:[A-Z]\.){2,}")


@lru_cache(maxsize=48000)
def canon(raw):
    if raw[0].isdigit() or raw[0] in "+-":
        try:
            return format(float(raw.rstrip("%")) / (100 if raw.endswith("%") else 1), ".9g")
        except (ValueError, OverflowError):
            return raw
    s = raw.casefold()
    if not s.isascii():
        s = STRIP.sub("", unicodedata.normalize("NFKD", s))
    if s in MONTH:
        return MONTH[s]
    return NUM.get(s, s)


def clean(s):
    s = s.replace("−", "-").replace("’", "'").replace("n't", " not")
    s = DATE.sub(r"\1 \2 \3", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", s)
    s = ACRO.sub(lambda m: m[0].replace(".", ""), s)
    return CONF.sub(" ", s)


class Evidence(NamedTuple):
    core: set
    named: set
    count: set
    spans: set
    positive: set
    negative: set
    body: set
    pairs: set
    blocked: bool


def question(q):
    return {canon(s) for s in TOKEN.findall(clean(q[:800] + " " + q[-800:]))}


def encode(q, text):
    s = clean(text)
    marked = list(MARK.finditer(s))
    if "\\boxed{" in s:
        raw = s.rsplit("\\boxed{", 1)[1][:180]
    elif marked:
        raw = s[marked[-1].end() :].strip().split("\n", 1)[0][:210]
    elif len(s) < 300:
        raw = s
    else:
        raw = s[:125] + "\n" + s[-125:]
    core = set()
    named = set()
    count = set()
    spans = set()
    pos = set()
    neg = set()
    pairs = set()
    for k, txt in enumerate((s, raw)):
        prev = None
        scope = 0
        for tok in TOKEN.findall(txt):
            if tok in (".", "!", "?", ";", "。", "\n"):
                scope = 0
                prev = None
                continue
            t = canon(tok)
            if t in NEG:
                scope = 4
                continue
            if t in ("but", "instead", "however"):
                scope = 0
            is_num = t[0].isdigit() or t[0] in "+-"
            if t in SKIP or t in q or (len(t) < 2 and not is_num):
                continue
            if scope > 0:
                scope -= 1
                if k == 0:
                    neg.add(t)
                prev = None
                continue
            if k:
                core.add(t)
                if is_num:
                    count.add(t)
                elif tok[0].isupper() and len(tok) > 1:
                    named.add(t)
                if prev:
                    spans.add((prev, t))
            else:
                pos.add(t)
                if prev:
                    pairs.add((prev, t))
            prev = t
    blocked = not s or (not marked and bool(CAUTION.search(s[:220])))
    return Evidence(core, named, count, spans, pos, neg - pos, pos | neg, pairs, blocked)


def directed(a, b, overlap):
    if a.blocked or b.blocked or not a.core:
        return (0.0, 0.0, 0.0, 0.0, overlap, 0.0, 0.0, 0.0)
    support = len(a.core & b.positive) / len(a.core)
    entities = len(a.named & b.positive) / len(a.named) if a.named else 0.0
    numbers = len(a.count & b.positive) / len(a.count) if a.count else 0.0
    span = len(a.spans & b.pairs) / len(a.spans) if a.spans else 0.0
    denial = len(a.core & b.negative) / len(a.core)
    named_clash = (1 - entities) if a.named and b.named else 0.0
    number_clash = (1 - numbers) if a.count and b.count else 0.0
    return (support, entities, numbers, span, overlap, denial, named_clash, number_clash)


def pairrow(data):
    prompt, texts = data
    q = question(prompt)
    n = len(texts)
    out = np.zeros((n, n, len(FIELDS)), np.float32)
    enc = {}
    for j, text in enumerate(texts):
        if text is None:
            continue
        a = encode(q, text)
        for k, b in enc.items():
            overlap = 2 * len(a.body & b.body) / max(1, len(a.body) + len(b.body))
            out[j, k] = directed(a, b, overlap)
            out[k, j] = directed(b, a, overlap)
        enc[j] = a
    return out


def build(root: Path):
    """Сохранить признаки в verifier/align.npy в порядке строк матрицы данных."""
    root = Path(root)
    d = np.load(root / "matrices" / "records.npz", allow_pickle=False)
    names = d["models"].tolist()
    avail = d["eligible"]
    with (root / "matrices" / "questions.jsonl").open(encoding="utf8") as f:
        ids = {json.loads(line): i for i, line in enumerate(f)}
    n, m = avail.shape
    assert len(ids) == n
    texts = [[None] * m for i in range(n)]
    cache = root / "full-cache"
    for run in json.loads((cache / "manifest.json").read_text(encoding="utf8"))["runs"]:
        fn = cache / run["file"]
        j = names.index(run["model"])
        with fn.open(encoding="utf8") as stream:
            for line in stream:
                _, q, s = json.loads(line)[:3]
                i = ids[q]
                assert avail[i, j] and texts[i][j] is None and isinstance(s, str)
                s = s.rsplit("</think>", 1)[-1].strip()
                texts[i][j] = s if len(s) < 1350 else s[:585] + "\n" + s[-760:]
    assert sum(x is not None for row in texts for x in row) == avail.sum()
    out = np.zeros((n, m, m, len(FIELDS)), np.float32)
    print("Ответы сопоставлены с запросами", flush=True)
    with get_context("spawn").Pool(2) as pool:
        jobs = ((q, texts[i]) for q, i in ids.items())
        for i, row in enumerate(pool.imap(pairrow, jobs, chunksize=32)):
            out[i] = row
            if i % 3000 == 0:
                print("Обработано строк", i, flush=True)
    assert np.isfinite(out).all()
    target = root / "verifier"
    target.mkdir(exist_ok=True)
    np.save(target / "align.npy", out)
    print(out.shape, out.dtype, flush=True)
