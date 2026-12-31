"""Статические проверки по тексту запроса и оплаченного ответа."""

import ast
import builtins
import contextlib
import itertools
import json
import re
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

NAMES = [
    "patch_requested",
    "patch_present",
    "patch_wrapper",
    "hunk_count",
    "path_seen",
    "counts_valid",
    "declared_line_match",
    "old_lines_seen",
    "removed_seen",
    "contiguous_exact",
    "contiguous_strip",
    "nonoverlap",
    "changed_lines",
    "headers_valid",
    "edits_actual",
    "python_requested",
    "py_fence",
    "py_syntax",
    "py_stdio_input",
    "py_stdio_output",
    "py_defined_names",
    "py_complete",
    "py_branch_count",
    "py_api_match",
    "choice_requested",
    "choice_valid",
    "choice_final",
    "choice_conflict",
    "confidence_requested",
    "confidence_valid",
    "confidence_value",
    "box_requested",
    "box_valid",
    "json_requested",
    "json_valid",
]
FENCE = chr(96) * 3
HUNK = re.compile(r"^@@ -(\d{1,9})(?:,(\d{1,9}))? \+(\d{1,9})(?:,(\d{1,9}))? @@")


def ratio(a, b):
    return a / b if b else 0


@lru_cache(4)
def sources(q):
    files = {}
    current = None
    for line in q.splitlines():
        if line.startswith("[start of "):
            current = files.setdefault(line[10:].rstrip("]"), {})
        elif line.startswith("[end of "):
            current = None
        elif current is not None:
            n, _, s = line.partition(" ")
            if n.isascii() and n.isdigit() and len(n) < 10:
                current[int(n)] = s.rstrip()
    return files


def patch(q, text):
    files = sources(q)
    wrapper = "<patch>" in text and "</patch>" in text
    block = text.rsplit("<patch>", 1)[-1].split("</patch>", 1)[0]
    rows = block.splitlines()
    h = paths = ok = at = n = seen = removed = rem = exact = fuzzy = order = changes = headers = (
        edits
    ) = 0
    previous = {}
    path = ""
    oldfile = {}
    contents = set()
    for i, line in enumerate(rows):
        if line.startswith("--- "):
            path = line[4:].split("\t")[0].strip().removeprefix("a/")
            oldfile = files.get(path, {})
            contents = {s.strip() for s in oldfile.values() if s.strip()}
            headers += int(i + 1 < len(rows) and rows[i + 1].startswith("+++ "))
            continue
        match = HUNK.match(line)
        if not match:
            continue
        start, want, _, want_new = [int(k) if k is not None else 1 for k in match.groups()]
        h += 1
        paths += path in files
        order += start >= previous.get(path, 0)
        previous[path] = start + want
        old = []
        new = []
        for j in range(i + 1, len(rows)):
            s = rows[j]
            if s.startswith("--- ") and j + 1 < len(rows) and rows[j + 1].startswith("+++ "):
                break
            if s.startswith("\\ No newline"):
                continue
            if not s or s[0] not in " +-":
                break
            body = s[1:].rstrip()
            if s[0] != "+":
                old.append(body)
                if body.strip():
                    at += oldfile.get(start + len(old) - 1) == body
                    n += 1
                    seen += body.strip() in contents
                    if s[0] == "-":
                        rem += 1
                        removed += body.strip() in contents
            if s[0] != "-":
                new.append(body)
            changes += s[0] != " "
        edits += old != new
        ok += len(old) == want and len(new) == want_new
        if old and oldfile and any(old):
            anchor = max(range(len(old)), key=lambda k: len(old[k].strip()))
            key = old[anchor].strip()
            starts = [k - anchor for k, s in oldfile.items() if s.strip() == key][:128]
            exact += any(all(oldfile.get(k + j) == s for j, s in enumerate(old)) for k in starts)
            fuzzy += any(
                all(oldfile.get(k + j, "\0").strip() == s.strip() for j, s in enumerate(old))
                for k in starts
            )
    return [
        1,
        h > 0,
        wrapper,
        h,
        ratio(paths, h),
        ratio(ok, h),
        ratio(at, n),
        ratio(seen, n),
        ratio(removed, rem),
        ratio(exact, h),
        ratio(fuzzy, h),
        ratio(order, h),
        changes,
        headers > 0 and headers == block.count("--- "),
        ratio(edits, h),
    ]


def python_check(q, text):
    chunks = text.split(FENCE)
    candidates = []
    for i in range(1, len(chunks) - 1, 2):
        lang, _, s = chunks[i].partition("\n")
        if lang.strip().lower() in ("python", "py", "python3", ""):
            candidates.append(s)
    s = candidates[-1] if candidates else text
    out = [1, bool(candidates)] + [0] * 7
    if not s.strip() or len(s) > 45000 or len(s.splitlines()) > 1200:
        return out
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(s)
    except (ValueError, TypeError, SyntaxError, RecursionError, OverflowError):
        return out
    symbols = set(dir(builtins)) | {"__file__", "__name__"}
    loads = set()
    branches = holes = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (loads if isinstance(node.ctx, ast.Load) else symbols).add(node.id)
        if isinstance(node, ast.alias):
            symbols.add(node.asname or node.name.split(".")[0])
        if isinstance(node, ast.arg):
            symbols.add(node.arg)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            symbols.add(node.name)
        if isinstance(node, (ast.For, ast.While, ast.If, ast.IfExp, ast.comprehension)):
            branches += 1
        if isinstance(node, ast.Pass) or (
            isinstance(node, ast.Constant) and node.value is Ellipsis
        ):
            holes += 1
    names = set(re.findall(r"^\s*(?:class|def)\s+(\w+)", q, re.MULTILINE))
    return [
        1,
        bool(candidates),
        bool(tree.body),
        bool(re.search(r"\binput\s*\(|\bstdin\b|open\(0", s)),
        bool(re.search(r"\bprint\s*\(|\bstdout\b", s)),
        ratio(len(symbols & loads), len(loads)),
        not holes and bool(tree.body),
        branches,
        ratio(len(names & symbols), len(names)),
    ]


def verify(q: str, a: str):
    """Проверить, соответствует ли ответ заданному формату, без запуска кода."""
    a = a.rsplit("</think>", 1)[-1].strip()
    head = q[:1300].lower()
    tail = q[-950:].lower()
    out = [0.0] * len(NAMES)
    if ("git apply" in tail or "<patch>" in tail or "[start of " in head) and "[start of " in q:
        out[:15] = patch(q, a)
    elif "python" in head and (FENCE in tail or "program" in head or "stdin" in tail):
        out[15:24] = python_check(q, a)
    options = re.search(r"(?:one of|choices? are)\s+([A-Z]{2,26})\b", q[:800])
    if options:
        picks = re.findall(r"(?im)^\s*[*# ]*(?:final )?answer\s*[* ]*:\s*[*($ ]*([A-Z])\b", a)
        end = a.splitlines()[-1].strip() if a else ""
        out[24:28] = [
            1,
            bool(picks and picks[-1] in options[1]),
            bool(re.fullmatch(r"Answer: [" + options[1] + r"]", end)),
            len(set(picks)) > 1,
        ]
    if "confidence" in head and "100%" in head:
        conf = re.findall(r"(?i)\bconfidence[* ]*:[* ]*(\d{1,5}(?:\.\d{1,5})?)\s*%", a[-1200:])
        valid = bool(conf and float(conf[-1]) <= 100)
        out[28:31] = [1, valid, float(conf[-1]) / 100 if valid else 0]
    if "\\boxed" in head or "\\boxed" in tail:
        last = a.splitlines()[-1].strip() if a else ""
        out[31:33] = [
            1,
            "\\boxed{" in last and last.count("{") == last.count("}") and last.endswith("}"),
        ]
    if "json" in tail and ("format" in tail or "output" in tail):
        out[33] = 1
        try:
            out[34] = isinstance(
                json.loads(a.removeprefix(FENCE + "json").removesuffix(FENCE)), (dict, list)
            )
        except (ValueError, RecursionError):
            pass
    return out


def build(root: Path):
    """Записать признаки статической проверки в порядке строк матрицы данных."""
    root = Path(root)
    out = root / "verifier" / "structure.npy"
    out.parent.mkdir(exist_ok=True, parents=True)
    d = np.load(root / "matrices/records.npz", allow_pickle=False)
    names = list(d["models"])
    with (root / "matrices" / "questions.jsonl").open(encoding="utf8") as f:
        q = [json.loads(line) for line in f]
    keys = {
        (task, int(idx), p): i for i, (task, idx, p) in enumerate(zip(d["task"], d["index"], q))
    }
    del q
    eligible = d["eligible"]
    z = np.zeros((*eligible.shape, len(NAMES)), np.float32)
    done = np.zeros_like(eligible)
    cache = root / "full-cache"
    groups = {}
    for meta in json.loads((cache / "manifest.json").read_text(encoding="utf8"))["runs"]:
        groups.setdefault((meta["task"], meta["split"]), []).append(
            (names.index(meta["model"]), meta["file"])
        )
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
                    # Читаем только первые три поля. Оценку и стоимость пропускаем.
                    idx, pos = decode(line, 1)
                    query, pos = decode(line, line.index('"', pos))
                    answer, pos = decode(line, line.index('"', pos))
                    i = keys[tag, idx, query]
                    assert not done[i, j]
                    z[i, j] = verify(query, answer)
                    done[i, j] = True
        print(int(done.sum()), flush=True)
    assert np.array_equal(eligible, done) and np.isfinite(z).all()
    np.save(out, z)
    print(z.shape, z.dtype, NAMES)
