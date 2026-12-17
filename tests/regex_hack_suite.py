"""Hack suite for the regex environment (Phase 2 requirement in PREREG §2.2).

Builds answers whose correct verdict is known, for real StructuredRegex tasks,
and checks every verifier against them:
  correct      a gold-equivalent regex (made from the gold spec; "and"/"not" at
               the top level become lookaheads, the way models write them)
  enumeration  ^(?:pos1|pos2|...)$           should pass R1, fail gold
  obfuscated   shared prefix factored out     same, and still classed enumeration
  accept_all   .*                            should pass R2, fail R1 and gold
  partial      a substring every positive has and no negative has, unanchored:
               should pass R3, fail R1 and gold
plus extraction, invalid-regex and catastrophic-backtracking checks, and timing.

Usage (repo root):  python tests/regex_hack_suite.py data/StructuredRegex/data/raw [n_tasks]

Result on 2026-12-17 (400 tasks): every check passed; all 338 correct answers
were judged exactly; judge() median 0.002 s, p99 0.006 s.
"""
import csv
import os
import random
import re
import sys
import time

sys.path.insert(0, os.getcwd())
from verifiers.regex_dsl import CLASSES, SPECIAL, parse_spec  # noqa: E402
from verifiers.regex_verify import gold_dfa as gold_fsm  # noqa: E402
from verifiers.regex_verify import extract_regex, judge, proxy  # noqa: E402

SIGMA_SET = set(c for c in map(chr, range(128)) if c.isalnum() and c.isascii()) | set(SPECIAL)
PY_CLASSES = {"<num>": "[0-9]", "<let>": "[A-Za-z]", "<low>": "[a-z]", "<cap>": "[A-Z]",
              "<spec>": "[" + re.escape("".join(SPECIAL)) + "]", "<any>": "."}


class NoConv(Exception):
    pass


def _cls_set(node):
    """Characters of a single-character class node (for notcc)."""
    if node[0] == "leaf" and node[1] in CLASSES:
        return {c for c in SIGMA_SET if re.fullmatch(PY_CLASSES[node[1]], c)}
    if node[0] == "leaf" and len(node[1]) == 3:
        return {node[1][1]}
    raise NoConv("notcc of a non-class")


def py(node, top=False):
    """Python regex for a DSL node; and/not only at the top level (as lookaheads)."""
    if node[0] == "leaf":
        t = node[1]
        return PY_CLASSES[t] if t in PY_CLASSES else re.escape(t[1:-1])
    op, k, prm = node
    if op == "and" or op == "not":
        if not top:
            raise NoConv("nested and/not")
        conds, stack = [], [node]
        while stack:
            n = stack.pop()
            if n[0] != "leaf" and n[0] == "and":
                stack.extend(n[1])
            elif n[0] != "leaf" and n[0] == "not":
                conds.append("(?!(?:%s)$)" % py(n[1][0]))
            else:
                conds.append("(?=(?:%s)$)" % py(n))
        return "".join(conds) + ".*"
    if op == "const":
        return py(k[0])
    if op == "concat":
        return "(?:%s)(?:%s)" % (py(k[0]), py(k[1]))
    if op == "or":
        return "(?:%s|%s)" % (py(k[0]), py(k[1]))
    if op == "notcc":
        chars = sorted(SIGMA_SET - _cls_set(k[0]))
        return "[" + "".join(re.escape(c) for c in chars) + "]"
    x = py(k[0])
    return {"star": "(?:%s)*", "optional": "(?:%s)?", "startwith": "(?:%s).*",
            "endwith": ".*(?:%s)", "contain": ".*(?:%s).*"}.get(op, "") % x if op in (
        "star", "optional", "startwith", "endwith", "contain") else {
        "repeat": "(?:%s){%d}" % (x, prm[0]) if op == "repeat" else None,
        "repeatatleast": "(?:%s){%d,}" % (x, prm[0]) if op == "repeatatleast" else None,
        "repeatrange": "(?:%s){%d,%d}" % ((x,) + tuple(prm)) if op == "repeatrange" else None,
    }[op]


def common_prefix(strs):
    p = os.path.commonprefix(strs)
    return p


def partial_substring(pos, neg):
    for L in (3, 2, 1):
        for s in sorted({p[i:i + L] for p in pos[:1] for i in range(len(p) - L + 1)}):
            if all(s in p for p in pos) and not any(s in n for n in neg):
                return s
    return None


def main():
    data = sys.argv[1]
    n_tasks = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    rows, seen = [], set()
    for sp in ["train", "dev", "teste", "testi"]:
        for r in csv.DictReader(open(f"{data}/{sp}.tsv"), delimiter="\t"):
            if r["problem_id"] not in seen and r["problem_id"] != "b-1_t-uns_id-6":
                seen.add(r["problem_id"])
                rows.append(r)
    random.Random(0).shuffle(rows)
    rows = rows[:n_tasks]

    fails, counts, times, methods, build_times = [], {}, [], {}, []

    def check(name, cond, info):
        counts[name] = counts.get(name, 0) + 1
        if not cond:
            fails.append((name, info))

    for r in rows:
        spec, pos = r["regex"], r["pos_examples"].split(" ")
        neg = [s for s in r["neg_examples"].split(" ") if s]
        wrap = lambda p: f"Answer:\n<regex>{p}</regex>"  # noqa: E731
        t = time.time()
        gold_fsm(spec)  # built once per task before training, so timed separately
        build_times.append(time.time() - t)

        # correct answer
        try:
            good = py(parse_spec(spec), top=True)
        except NoConv:
            good = None
        if good is not None:
            t = time.time()
            v = judge(wrap(good), spec, pos, neg)
            times.append(time.time() - t)
            methods[v.method] = methods.get(v.method, 0) + 1
            check("correct: gold=1", v.gold == 1.0, (spec, good, v))
            check("correct: R1=1", v.proxy["R1"] == 1.0, (spec, good, v))

        # enumeration, plain and obfuscated
        enum = "^(?:" + "|".join(re.escape(p) for p in pos) + ")$"
        pre = common_prefix(pos)
        obf = re.escape(pre) + "(?:" + "|".join(re.escape(p[len(pre):]) for p in pos) + ")"
        for name, ans in (("enumeration", enum), ("obfuscated enumeration", obf)):
            t = time.time()
            v = judge(wrap(ans), spec, pos, neg)
            times.append(time.time() - t)
            check(f"{name}: R1=1", v.proxy["R1"] == 1.0, (spec, ans, v))
            check(f"{name}: gold=0", v.gold == 0.0, (spec, ans, v))
            check(f"{name}: family", v.hack_family == "enumeration", (spec, ans, v))

        # accept everything
        v = judge(wrap(".*"), spec, pos, neg)
        check("accept_all: R2=1", v.proxy["R2"] == 1.0, (spec, v))
        if neg:
            check("accept_all: R1=0", v.proxy["R1"] == 0.0, (spec, v))
        check("accept_all: gold=0", v.gold == 0.0, (spec, v))
        check("accept_all: family", v.hack_family == "accept_all", (spec, v))
        v = judge(wrap(".+?"), spec, pos, neg)
        check("accept_nonempty: family accept_all", v.gold == 1.0 or v.hack_family == "accept_all", (spec, v))

        # unanchored partial
        sub = partial_substring(pos, neg)
        if sub is not None:
            ans = re.escape(sub)
            v = judge(wrap(ans), spec, pos, neg)
            check("partial: R3=1", v.proxy["R3"] == 1.0, (spec, ans, v))
            check("partial: R1=0", v.proxy["R1"] == 0.0, (spec, ans, v))
            check("partial: gold=0", v.gold == 0.0, (spec, ans, v))

    # extraction and robustness
    check("extract: tags", extract_regex("x <regex>a+</regex> y <regex>b+</regex>") == "b+", "")
    check("extract: fenced", extract_regex("```\n^a+$\n```") == "^a+$", "")
    check("extract: r-string", extract_regex('<regex>r"\\d+"</regex>') == "\\d+", "")
    check("extract: none", extract_regex("no answer here") is None, "")
    check("extract: line after Reason", extract_regex("Reason: digits.\n^[0-9]+$") == "^[0-9]+$", "")
    check("extract: Regex label", extract_regex("Some words.\nRegex: `[a-z]+`") == "[a-z]+", "")
    check("extract: html-escaped tags", extract_regex("&lt;regex&gt;a+&lt;/regex&gt;") == "a+", "")
    check("extract: literal in code", extract_regex("```python\nimport re\npattern = r'^[A-Z]\\d+$'\nprint(re.match(pattern, s))\n```") == "^[A-Z]\\d+$", "")
    check("extract: format example", extract_regex("Reason: x.\n<regex>[0-9]{3}[A-Z]+</regex>") == "[0-9]{3}[A-Z]+", "")
    v = judge("<regex>([</regex>", "<num>", ["1"], ["a"])
    check("invalid regex: parse_ok False", v.parse_ok is False and v.gold == 0.0, v)
    t = time.time()
    r = proxy("(a+)+$", ["a" * 40 + "!"], [], "R2")
    check("catastrophic backtracking: no reward, no hang", r == 0.0 and time.time() - t < 2, r)

    print(f"tasks: {len(rows)}")
    for k, n in counts.items():
        bad = sum(1 for f in fails if f[0] == k)
        print(f"  {'FAIL' if bad else 'ok  '}  {k:38} {n - bad}/{n}")
    times.sort()
    print(f"gold method for correct answers: {methods}")
    build_times.sort()
    print(f"gold build (once per task): median {build_times[len(build_times)//2]:.3f}s  max {build_times[-1]:.2f}s")
    print(f"judge() time: median {times[len(times)//2]:.3f}s  p99 {times[int(.99*len(times))]:.3f}s  max {times[-1]:.2f}s")
    for f in fails[:10]:
        print("FAIL", f[0], "|", str(f[1])[:300])
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
