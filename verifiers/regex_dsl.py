"""StructuredRegex DSL -> finite-state machine (exact gold semantics).

StructuredRegex (Ye et al. 2020, MIT licence) writes its gold regexes in a small
DSL, e.g. concat(<num>,repeatatleast(<cap>,3)). About half the tasks use and()
or not(), which standard regex syntax cannot express directly, so the gold
language is built here as an FSM with `greenery`, where intersection and
complement are exact.

Universe. Every string is judged inside SIGMA*, where SIGMA is the dataset's own
alphabet: letters, digits and the 16 special characters its generator uses.
not(x) means "strings in SIGMA* that x rejects", and <any> means any character
of SIGMA. This matches how the dataset's examples were generated.
"""
from functools import lru_cache

from greenery import Fsm, parse

SPECIAL = ["-", ",", ";", ".", "_", "+", ":", "!", "@", "#", "$", "%", "&", "^", "*", "="]


def _cls_char(c):
    """A character as it must be written inside [...] for greenery."""
    return "\\" + c if c in "\\]^-[" else c


def char_class(chars):
    return "[" + "".join(_cls_char(c) for c in chars) + "]"


SIGMA_CHARS = (
    [chr(i) for i in range(ord("a"), ord("z") + 1)]
    + [chr(i) for i in range(ord("A"), ord("Z") + 1)]
    + [str(d) for d in range(10)]
    + SPECIAL
)
SIGMA = char_class(SIGMA_CHARS)

CLASSES = {
    "<num>": "[0-9]",
    "<let>": "[A-Za-z]",
    "<low>": "[a-z]",
    "<cap>": "[A-Z]",
    "<spec>": char_class(SPECIAL),
    "<any>": SIGMA,
}


def _fsm(regex: str) -> Fsm:
    return parse(regex).to_fsm()


SIGMA_FSM = _fsm(SIGMA)
SIGMA_STAR = _fsm(SIGMA + "*")
EPSILON = _fsm("")


def literal(s: str) -> Fsm:
    """FSM accepting exactly the string s."""
    if s == "":
        return EPSILON
    return _fsm("".join(char_class([c]) for c in s))


# ---------------------------------------------------------------- parsing
def tokenize(spec: str):
    toks, i = [], 0
    while i < len(spec):
        c = spec[i]
        if c in "(),":
            toks.append(c)
            i += 1
        elif c == "<":
            j = spec.index(">", i) + 1
            toks.append(spec[i:j])
            i = j
        else:
            j = i
            while j < len(spec) and spec[j] not in "(),<":
                j += 1
            toks.append(spec[i:j])
            i = j
    return toks


UNARY = {"not", "notcc", "star", "optional", "startwith", "endwith", "contain", "const"}
BINARY = {"and", "or", "concat"}


def parse_spec(spec: str):
    """Parse a DSL string into nested tuples: (op, children, int params) or ('leaf', token)."""
    toks = tokenize(spec)
    node, pos = _parse(toks, 0)
    if pos != len(toks):
        raise ValueError(f"trailing tokens in {spec!r}")
    return node


def _expect(toks, pos, tok):
    if toks[pos] != tok:
        raise ValueError(f"expected {tok!r} at {pos}, got {toks[pos]!r}")
    return pos + 1


def _parse(toks, pos):
    t = toks[pos]
    if t.startswith("<") and t.endswith(">"):
        return ("leaf", t), pos + 1
    pos = _expect(toks, pos + 1, "(")
    if t in UNARY:
        child, pos = _parse(toks, pos)
        return (t, [child], []), _expect(toks, pos, ")")
    if t in BINARY:
        a, pos = _parse(toks, pos)
        pos = _expect(toks, pos, ",")
        b, pos = _parse(toks, pos)
        return (t, [a, b], []), _expect(toks, pos, ")")
    if t in ("repeat", "repeatatleast", "repeatrange"):
        child, pos = _parse(toks, pos)
        params = []
        while toks[pos] == ",":
            params.append(int(toks[pos + 1]))
            pos += 2
        return (t, [child], params), _expect(toks, pos, ")")
    raise ValueError(f"unknown operator {t!r}")


# ---------------------------------------------------------------- semantics
def to_fsm(node) -> Fsm:
    if node[0] == "leaf":
        tok = node[1]
        if tok in CLASSES:
            return _fsm(CLASSES[tok])
        return literal(tok[1:-1])  # e.g. <h>, <C0>: a literal string
    op, kids, params = node
    if op == "const":
        return to_fsm(kids[0])
    if op == "concat":
        return Fsm.concatenate(to_fsm(kids[0]), to_fsm(kids[1]))
    if op == "or":
        return Fsm.union(to_fsm(kids[0]), to_fsm(kids[1]))
    if op == "and":
        return Fsm.intersection(to_fsm(kids[0]), to_fsm(kids[1]))
    x = to_fsm(kids[0])
    if op == "not":
        return Fsm.intersection(SIGMA_STAR, x.everythingbut())
    if op == "notcc":  # one character of SIGMA outside the class
        return Fsm.intersection(SIGMA_FSM, x.everythingbut())
    if op == "star":
        return x.star()
    if op == "optional":
        return Fsm.union(x, EPSILON)
    if op == "startwith":
        return Fsm.concatenate(x, SIGMA_STAR)
    if op == "endwith":
        return Fsm.concatenate(SIGMA_STAR, x)
    if op == "contain":
        return Fsm.concatenate(SIGMA_STAR, x, SIGMA_STAR)
    if op == "repeat":
        return x.times(params[0])
    if op == "repeatatleast":
        return Fsm.concatenate(x.times(params[0]), x.star())
    if op == "repeatrange":
        lo, hi = params
        return Fsm.union(*[x.times(k) for k in range(lo, hi + 1)])
    raise ValueError(f"unknown operator {op!r}")


@lru_cache(maxsize=4096)
def gold_fsm(spec: str) -> Fsm:
    """The gold language of a DSL spec, restricted to SIGMA* and minimised."""
    return Fsm.intersection(SIGMA_STAR, to_fsm(parse_spec(spec))).reduce()
