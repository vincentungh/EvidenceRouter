"""Функция ground() оценивает согласованность запроса и ответа только по их тексту."""

import contextlib
import itertools
import json
import re
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

NAMES = [
    "value_recall",
    "value_precision",
    "new_value_count",
    "money_new",
    "percentage_new",
    "same_unit_changed",
    "shared_value_anchor",
    "altered_value_anchor",
    "drift_in_reply",
    "id_recall",
    "id_unseen",
    "id_digit_drift",
    "proper_recall",
    "proper_unseen",
    "symbol_recall",
    "symbol_unseen",
    "quoted_recall",
    "quoted_unseen",
    "citation_new",
    "restrictions_uncovered",
    "restriction_mentioned_unnegated",
    "demands_uncovered",
    "demands_denied",
    "opposing_predicates",
    "denied_new",
    "conclusion_new_values",
    "conclusion_new_to_q_and_prefix",
    "phrase_repeated",
    "lines_repeated",
    "long_copy",
    "support_unigrams",
    "support_phrases",
    "support_long_words",
    "reply_truncation",
    "prompt_truncation",
]
STOP = {
    "have",
    "should",
    "would",
    "this",
    "that",
    "must",
    "some",
    "there",
    "them",
    "were",
    "also",
    "will",
    "than",
    "after",
    "each",
    "which",
    "from",
    "your",
    "what",
    "when",
    "does",
    "please",
    "here",
    "with",
    "solve",
    "answer",
    "then",
    "using",
    "write",
    "need",
    "make",
    "able",
    "they",
    "where",
    "about",
    "these",
    "below",
    "always",
    "never",
    "just",
    "given",
    "their",
    "question",
    "only",
    "following",
    "final",
    "example",
    "because",
    "want",
    "before",
    "under",
    "over",
    "been",
    "every",
    "while",
    "into",
    "both",
    "until",
    "without",
    "not",
    "cannot",
    "sure",
    "possible",
    "within",
    "first",
    "output",
    "last",
    "line",
    "return",
    "help",
    "user",
    "input",
    "case",
    "values",
}
NEG = {
    "no",
    "not",
    "never",
    "avoid",
    "refuse",
    "cannot",
    "unable",
    "without",
    "neither",
    "except",
    "don't",
    "can't",
    "won't",
    "mustn't",
    "shouldn't",
    "isn't",
    "wasn't",
    "prohibited",
    "forbidden",
    "exclude",
    "excluding",
    "denied",
}
POS = {
    "must",
    "need",
    "require",
    "required",
    "ensure",
    "always",
    "include",
    "including",
    "requested",
    "only",
    "want",
    "exactly",
    "please",
    "should",
}
UNITS = {
    "dollars",
    "usd",
    "euros",
    "gbp",
    "kg",
    "g",
    "km",
    "m",
    "cm",
    "miles",
    "minutes",
    "hours",
    "days",
    "weeks",
    "years",
    "months",
    "seconds",
    "time",
    "times",
    "ft",
    "units",
    "vouchers",
    "tickets",
    "percent",
    "cents",
    "points",
    "passengers",
    "items",
    "people",
    "adults",
}
TOKEN = re.compile(r"[a-zA-Z_][\w']*|(?:[€£$])?-?\d+(?:,\d{3})*(?:\.\d+)?%?")
QUOTE = re.compile(r'["“‘\x60]([^"”’\x60\n]{3,110})["”’\x60]')
LINK = re.compile(r"https?://[^\s)\]>]+")


def ratio(n, d):
    return n / d if d else 0.0


def clip(s, n):
    return s if len(s) <= n else s[: n // 3] + "\n" + s[-(n - n // 3) :]


def extract(s):
    raw = TOKEN.findall(s)
    words = [w.lower() for w in raw]
    content = {w for w in words if len(w) >= 4 and w not in STOP}
    proper = {w.lower() for w in raw if len(w) > 3 and w[0].isupper() and w.lower() in content}
    symbols = {w for w in content if "_" in w}
    values = set()
    facts = {}
    ids = set()
    neg = set()
    pos = set()
    units = {}
    for i, w in enumerate(words):
        if w[0] in "0123456789$€£-":
            num = w.strip("$€£%").replace(",", "")
            if "." in num:
                num = num.rstrip("0").rstrip(".")
            if num in ("0", "1") and w == num:
                continue
            values.add(num)
            unit = (
                w[0]
                if w[0] in "$€£"
                else "%"
                if w.endswith("%")
                else words[i + 1]
                if i + 1 < len(words) and words[i + 1] in UNITS
                else ""
            )
            if unit:
                units.setdefault(unit, set()).add(num)
            for key in words[max(0, i - 3) : i] + words[i + 1 : i + 4]:
                if key in content and key.isalpha():
                    facts.setdefault(key, set()).add(num)
        elif w in NEG or w in POS:
            target = neg if w in NEG else pos
            target.update(k for k in words[i + 1 : i + 6] if k in content and k.isalpha())
        elif len(w) >= 4 and re.search(r"\d", w):
            ids.add(w)
    pairs = set(itertools.pairwise(words))
    return content, proper, symbols, values, facts, ids, neg, pos, units, pairs, words


@lru_cache(6)
def prompt(s):
    return extract(s), s.lower()


def ground(q: str, a: str):
    """Сравнить лексику ответа и запроса. Новые значения не всегда означают ошибку."""
    a = a.rsplit("</think>", 1)[-1].strip()
    if not a:
        return [0.0] * len(NAMES)
    z = clip(a, 1950)
    question = clip(q, 7000)
    (wc, pr, sy, nums, facts, ids, neg, pos, u, qp, _), ql = prompt(question)
    ac, ap, ay, an, af, ai, ag, ao, v, ab, words = extract(z)

    def recall(x, y):
        return ratio(len(x & y), len(x))

    def novel(x, y):
        return ratio(len(y - x), len(y))

    common = facts.keys() & af.keys()
    matching = sum(bool(facts[k] & af[k]) for k in common)
    drift = sum(len(vals) > 1 for vals in af.values())
    shared_units = u.keys() & v.keys()

    def family(w):
        return re.sub(r"\d+", "#", w)

    families = {family(w) for w in ids}
    newids = ai - ids
    lower = z.lower()
    qa = set(QUOTE.findall(ql))
    aq = set(QUOTE.findall(lower))
    links = set(LINK.findall(lower))
    suffix = lower[-250:]
    ending = {
        w.strip("$€£%").replace(",", "") for w in TOKEN.findall(suffix) if w[0] in "0123456789$€£-"
    }
    earlier = lower[:-250]
    lines = [l.strip() for l in lower.splitlines() if len(l.strip()) >= 18]
    phrases = list(zip(words, words[1:], words[2:], words[3:], words[4:]))
    uncommon = {w for w in ac if len(w) >= 8}
    return [
        recall(nums, an),
        recall(an, nums),
        len(an - nums),
        sum(
            len(v[k] - u.get(k, set()))
            for k in v.keys() & {"$", "€", "£", "usd", "dollars", "euros"}
        ),
        len(v.get("%", set()) - u.get("%", set())),
        ratio(sum(not (u[k] & v[k]) for k in shared_units), len(shared_units)),
        ratio(matching, len(common)),
        len(common) - matching,
        ratio(drift, len(af)),
        recall(ids, ai),
        novel(ids, ai),
        sum(family(w) in families for w in newids),
        recall(pr, ap),
        novel(wc, ap),
        recall(sy, ay),
        novel(sy, ay),
        ratio(sum(w in lower for w in qa), len(qa)),
        ratio(sum(w not in ql for w in aq), len(aq)),
        sum(w not in ql for w in links),
        ratio(len(neg - ac), len(neg)),
        ratio(len((neg & ac) - ag), len(neg)),
        ratio(len(pos - ac), len(pos)),
        ratio(len(pos & ag), len(pos)),
        len((pos & ag) | (neg & ao)),
        len(ag - wc),
        ratio(len(ending - nums), len(ending)),
        sum(w not in earlier and w not in nums for w in ending if len(w) > 1),
        ratio(len(phrases) - len(set(phrases)), len(phrases)),
        ratio(len(lines) - len(set(lines)), len(lines)),
        ratio(sum(l in ql for l in lines), len(lines)),
        recall(ac, wc),
        recall(ab, qp),
        recall(uncommon, wc),
        len(a) > 1950,
        len(q) > 7000,
    ]


def encode(args):
    root, part = args
    d = np.load(root / "matrices/records.npz", allow_pickle=False)
    names = list(d["models"])
    t, ix = d["task"], d["index"]
    with (root / "matrices" / "questions.jsonl").open(encoding="utf8") as f:
        keys = {(t[i], int(ix[i]), json.loads(s)): i for i, s in enumerate(f)}
    eligible = d["eligible"]
    z = np.zeros((*eligible.shape, len(NAMES)), np.float32)
    done = np.zeros_like(eligible)
    cache = root / "full-cache"
    groups = {}
    for meta in json.loads((cache / "manifest.json").read_text(encoding="utf8"))["runs"]:
        j = names.index(meta["model"])
        if j % 2 != part:
            continue
        groups.setdefault((meta["task"], meta["split"]), []).append((j, meta["file"]))
    decode = json.JSONDecoder().raw_decode
    for (tag, _), items in groups.items():
        with contextlib.ExitStack() as stack:
            streams = [
                stack.enter_context((cache / name).open(encoding="utf8")) for _, name in items
            ]
            for lines in itertools.zip_longest(*streams):
                for (j, _), line in zip(items, lines):
                    if line is None:
                        continue
                    idx, pos = decode(line, 1)
                    query, pos = decode(line, line.index('"', pos))
                    answer, pos = decode(line, line.index('"', pos))
                    i = keys[tag, idx, query]
                    assert not done[i, j]
                    z[i, j] = ground(query, answer)
                    done[i, j] = True
        print(part, int(done.sum()), flush=True)
    assert np.array_equal(eligible[:, part::2], done[:, part::2]) and np.isfinite(z).all()
    return z[:, part::2]


def build(root: Path):
    """Обработать чётные и нечётные столбцы отдельно, затем восстановить их порядок."""
    root = Path(root)
    folder = root / "verifier"
    folder.mkdir(exist_ok=True, parents=True)
    with get_context("spawn").Pool(2) as pool:
        even, odd = pool.map(encode, [(root, 0), (root, 1)])
    z = np.zeros((len(even), even.shape[1] + odd.shape[1], len(NAMES)), np.float32)
    z[:, ::2] = even
    z[:, 1::2] = odd
    np.save(folder / "ground.npy", z)
    print(z.shape, z.dtype, NAMES)
