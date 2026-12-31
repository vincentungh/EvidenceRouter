"""Признаки запроса и одного оплаченного ответа.

Порядок столбцов в четырёх блоках одинаков при обучении и проверке.
При вычислении признаков одной модели ответы других моделей не используются.
"""

import re

import numpy as np

PROMPT_WORDS = [
    "answer",
    "question",
    "step",
    "choice",
    "solve",
    "format",
    "following",
    "below",
    "issue",
    "python",
    "problem",
    "system",
    "user",
    "testing",
    "equation",
    "which",
    "what",
    "when",
    "why",
    "how",
    "given",
    "need",
    "provide",
    "file",
    "code",
    "return",
    "number",
    "value",
    "result",
    "let",
    "find",
    "compute",
    "many",
    "first",
    "list",
    "agent",
    "example",
    "explanation",
    "time",
    "true",
    "false",
    "line",
    "probability",
    "confidence",
    "input",
    "output",
    "process",
    "case",
    "possible",
    "minimum",
    "maximum",
    "exact",
    "energy",
    "cost",
    "order",
    "name",
    "function",
    "one",
    "help",
    "required",
    "using",
]
PROMPT_PATTERNS = (
    r"\n[a-z][\).] ",
    r"\b(?:19|20)\d\d\b",
    r"\d+\.\d+",
    r"^\w+\s+\w+\s+",
    r"\n\n",
    r"\b\w{10,}\b",
    r"\d{4}",
    r"\b\w+_\w+",
    r"[a-z]+://",
    r"\[[a-z]",
    r"\d+\s*[+\-*/]\s*\d+",
    r"\bnote\b",
    r"\n\d+\.",
    r"(\S)\1\1",
    r"\n\s+\S",
)
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+(?:\.[0-9]+)?|[\u4e00-\u9fff]")
TERM = re.compile(r"[a-z][a-z0-9_]{3,}|[\u4e00-\u9fff]{2,6}")
WORD = re.compile(r"[a-z]{3,}")
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
MARK = re.compile(
    r"(?:answer|boxed|option|result|choice)\s*[:=$*{\\(\s]*([a-z]|-?[0-9]+(?:\.[0-9]+)?)\b"
)
HEDGE = re.compile(
    r"\b(?:unlikely|maybe|possibly|guess|uncertain|incorrect|unsure|cannot|couldn't|can't|"
    r"don't|unable|unclear|ambiguous|sorry|apologize|confident|unfortunately|unknown|"
    r"difficult|not sure|no information|not enough|not able|not possible|no answer|"
    r"not available|verify|reliable|i think|instead|inconsistent|alternative|contradiction|"
    r"conflicting|plausible|controversial)\b"
)
CONFIDENCE = re.compile(r"(?:confidence|probability)[^\d\n]{0,16}(\d{1,3}(?:\.\d+)?)")
TAIL_WORDS = (
    "i ",
    "not ",
    "but ",
    "wait",
    "however",
    "no ",
    "sorry",
    "answer",
    "therefore",
    "possible",
    "could",
    "or ",
    "if ",
    "wrong",
    "assume",
    "fact",
    "please",
    "sure",
    "confidence",
    "might",
)
STYLE_WORDS = (
    "sorry",
    "transfer",
    "unable",
    "unknown",
    "not sure",
    "cannot",
    "can’t",
    "can't",
    "don't",
    "failed",
    "timeout",
    "confirm",
    "success",
    "unfortunately",
    "maybe",
    "probably",
    "likely",
    "possible",
    "incorrect",
    "check",
    "test",
    "issue",
    "error",
    "change",
    "function",
    "return",
    "solution",
    "because",
    "please",
    "answer",
    "fixed",
    "human",
    "agent",
    "necessary",
    "apolog",
    "sure",
    "must",
    "hope",
    "here",
    "according",
    "believe",
    "certain",
    "prove",
    "other",
    "exact",
    "think",
    "correct",
    " final",
    "wrong",
    "unless",
    "should",
    "is not",
    "however",
    "thank",
    "found",
    "need",
    "explain",
    "worked",
    "attempt",
    "information",
    "context",
    "assum",
)


def question(prompt: str) -> list[int]:
    """Возвращает 136 признаков запроса, доступных до первого вызова модели."""
    # Учитываем оба фрагмента, даже если в коротких запросах они пересекаются.
    sample = (prompt[:2800] + prompt[-800:]).lower()
    words, lines = sample.split(), sample.splitlines()
    result = [
        len(prompt),
        len(prompt.encode()),
        len(words),
        len(set(words)),
        len(lines),
        len(lines[0]) if lines else 0,
        max(map(len, lines), default=0),
        len(re.findall("[A-Z]", prompt[:500])),
        len(re.findall("[a-z]", sample)),
        len(re.findall(r"[^\x00-\x7f]", sample)),
        len(re.findall("[0-9]", sample)),
        len(re.findall(r"\d+", sample)),
    ]
    for part in (prompt[:100], prompt[-120:], sample):
        result.extend(
            part.count(c)
            for c in (
                "\n",
                "?",
                ":",
                " ",
                "#",
                ".",
                ",",
                "\\",
                "$",
                "[",
                ")",
                "{",
                "_",
                "-",
                "<",
                chr(96),
            )
        )
    result.extend(sample.count(word) for word in PROMPT_WORDS)
    result.extend(int(bool(re.search(p, sample))) for p in PROMPT_PATTERNS)
    return result


def _reply(prompt: str, raw: str, answer: str) -> np.ndarray:
    sample = answer[:2000] + answer[max(2000, len(answer) - 1000) :]
    tokens = TOKEN.findall(sample.lower())
    n, unique = len(tokens), len(set(tokens))
    shape = [
        len(answer),
        len(sample),
        n,
        unique,
        unique / max(1, n),
        sum(w.isnumeric() for w in tokens),
        sum(len(w) > 7 for w in tokens),
        len(re.findall("[A-Z]", sample)),
        len(re.findall("[^ -~]", sample)),
        *(
            sample.count(c)
            for c in ("\n", " ", "?", "$", ":", ".", ",", "/", "=", "*", "(", "{", "-", "#", '"')
        ),
    ]
    tail = answer[-1200:].lower()
    seq = TOKEN.findall(tail)
    words = set(seq)
    nums, marked = NUMBER.findall(tail), MARK.findall(tail)
    prompt_words = set(TOKEN.findall(prompt[:1024].lower()))
    hints = [
        len(raw),
        len(answer),
        len(raw) - len(answer),
        len(answer) / max(1, len(prompt)),
        len(TOKEN.findall(tail.rsplit("\n", 1)[-1])),
        len(nums),
        len(marked),
        len(HEDGE.findall(answer[:600].lower())),
        len(HEDGE.findall(tail)),
        len(answer.splitlines()[-1]) if answer else 0,
        len(prompt),
        len(words & prompt_words) / max(len(words), 1),
        int(answer.endswith((".", "!", "?", ")", "]", "}", '"'))),
        int(not answer),
        len(set(nums)),
        len(set(marked)),
        len(set(seq[-40:])),
        *(tail.count(w) for w in TAIL_WORDS),
    ]
    return np.log1p(shape + hints)


def _novelty(prompt: str, answer: str) -> list[float]:
    def terms(s):
        return set(TERM.findall(s.lower()))

    sample = answer[:1700] + answer[max(1700, len(answer) - 1800) :]
    qw, sw = terms(prompt), terms(sample)
    front, tail = terms(answer[:400]), terms(answer[-400:])
    common = len(qw & sw)
    lines = [line.strip() for line in sample.splitlines() if line.strip()]
    fence = chr(96) * 3
    return [
        len(terms(answer) - qw),
        common,
        common / max(1, len(qw)),
        common / max(1, len(sw)),
        len(set(lines)) / max(1, len(lines)),
        len(front & qw),
        len(tail & qw),
        len(front & tail),
        *(
            sample.count(c)
            for c in ("+", "-", "@@", "...", chr(96), "\\", '"', "?", "\n\n", "==", "<", ">")
        ),
        *(int(answer.count(a) == answer.count(b)) for a, b in (("(", ")"), ("[", "]"), ("{", "}"))),
        int(answer.count(fence) % 2 == 0),
        int(answer.endswith(("}", ".", ")", chr(96)))),
    ]


def _style(prompt: str, raw: str, answer: str) -> list[float]:
    lower = answer.lower()
    text = lower[:850] + " " + lower[-850:]
    qw = set(WORD.findall(prompt[:1200].lower()))
    words = WORD.findall(text)
    unique = set(words)
    common = len(unique & qw)
    confidence = CONFIDENCE.findall(text)
    return [
        len(lower),
        len(unique),
        common / max(1, len(unique)),
        common / max(1, len(qw)),
        len(unique) / max(1, len(words)),
        int(bool(lower)),
        float(confidence[-1]) if confidence else -1,
        len(lower) / (len(raw) + 1),
        *(int(text.endswith(c)) for c in (".", "?", ">", "}", chr(96))),
        lower.count(chr(96) * 3) % 2,
        len(lower.rsplit("\n", 1)[-1]),
        *(w in text for w in STYLE_WORDS),
    ]


def response_features(prompt: str, raw: str):
    """Возвращает признаки структуры, лексической новизны и стиля в порядке записи."""
    answer = raw.rsplit("</think>", 1)[-1].strip()
    return _reply(prompt, raw, answer), _novelty(prompt, answer), _style(prompt, raw, answer)
