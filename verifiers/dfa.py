"""Small exact automaton engine over the StructuredRegex alphabet SIGMA (78 chars).

Why not greenery: it is pure Python with general alphabets and was ~0.6 s per
judgement in Phase 2 profiling, too slow for 64 rollouts per training step.
Here the alphabet is fixed, character sets are bitmasks, and Python regexes are
read with Python's own parser (re._parser), so their meaning matches Python.

Supported Python regex features: literals, classes (ranges, \\d \\w \\s and their
negations, negated classes), ., alternation, groups (capturing, non-capturing,
named, atomic), greedy/lazy/possessive repeats, ^/\\A at the start of the whole
match or of every top-level branch, $/\\Z likewise at the end, and lookaheads
(?=...) (?!...) at the very start of the pattern. Anything else raises
Unsupported, and the caller falls back to sampled checking.
"""
import random
import re
import warnings
import re._constants as C
import re._parser as P

SPECIAL = ["-", ",", ";", ".", "_", "+", ":", "!", "@", "#", "$", "%", "&", "^", "*", "="]
SIGMA_CHARS = (
    [chr(i) for i in range(ord("a"), ord("z") + 1)]
    + [chr(i) for i in range(ord("A"), ord("Z") + 1)]
    + [str(d) for d in range(10)]
    + SPECIAL
)
N = len(SIGMA_CHARS)
IDX = {c: i for i, c in enumerate(SIGMA_CHARS)}
FULL = (1 << N) - 1
MAX_DFA_STATES = 20000
MAX_REPEAT_EXPANSION = 60


class Unsupported(Exception):
    pass


def mask_of(pred) -> int:
    m = 0
    for i, c in enumerate(SIGMA_CHARS):
        if pred(c):
            m |= 1 << i
    return m


def mask_chars(chars) -> int:
    return mask_of(lambda c: c in chars)


# ---------------------------------------------------------------- NFA (Thompson)
class NFA:
    def __init__(self):
        self.eps = []    # state -> [targets]
        self.edges = []  # state -> [(mask, target)]

    def new(self):
        self.eps.append([])
        self.edges.append([])
        return len(self.eps) - 1

    def chars(self, mask):
        s, e = self.new(), self.new()
        if mask:
            self.edges[s].append((mask, e))
        return s, e

    def empty(self):  # matches only ""
        s, e = self.new(), self.new()
        self.eps[s].append(e)
        return s, e

    def nothing(self):
        return self.new(), self.new()

    def cat(self, frags):
        if not frags:
            return self.empty()
        s, e = frags[0]
        for s2, e2 in frags[1:]:
            self.eps[e].append(s2)
            e = e2
        return s, e

    def alt(self, frags):
        s, e = self.new(), self.new()
        for fs, fe in frags:
            self.eps[s].append(fs)
            self.eps[fe].append(e)
        return s, e

    def star(self, frag):
        s, e = self.new(), self.new()
        fs, fe = frag
        self.eps[s] += [fs, e]
        self.eps[fe] += [fs, e]
        return s, e

    def repeat(self, make, lo, hi):
        """make() builds a fresh copy of the repeated fragment; hi=None means unbounded."""
        if lo > MAX_REPEAT_EXPANSION or (hi is not None and hi - lo > MAX_REPEAT_EXPANSION):
            raise Unsupported("repeat count too large")
        parts = [make() for _ in range(lo)]
        if hi is None:
            parts.append(self.star(make()))
        else:
            for _ in range(hi - lo):
                parts.append(self.alt([make(), self.empty()]))
        return self.cat(parts)

    def embed(self, dfa):
        """Insert a DFA as a fragment."""
        base = [self.new() for _ in range(len(dfa.trans))]
        e = self.new()
        for q, row in enumerate(dfa.trans):
            by_target = {}
            for c, t in enumerate(row):
                by_target[t] = by_target.get(t, 0) | (1 << c)
            for t, m in by_target.items():
                self.edges[base[q]].append((m, base[t]))
            if dfa.accept[q]:
                self.eps[base[q]].append(e)
        return base[0], e


def _closure(nfa, states):
    stack, seen = list(states), set(states)
    while stack:
        q = stack.pop()
        for t in nfa.eps[q]:
            if t not in seen:
                seen.add(t)
                stack.append(t)
    return frozenset(seen)


def determinize(nfa, frag):
    start, end = frag
    s0 = _closure(nfa, [start])
    index, trans, accept, work = {s0: 0}, [], [], [s0]
    while work:
        S = work.pop(0)
        row = [0] * N
        edges = [ed for q in S for ed in nfa.edges[q]]
        targets_per_char = [set() for _ in range(N)]
        for m, t in edges:
            while m:
                low = m & -m
                targets_per_char[low.bit_length() - 1].add(t)
                m ^= low
        cache = {}
        for c in range(N):
            key = frozenset(targets_per_char[c])
            if key not in cache:
                T = _closure(nfa, key) if key else frozenset()
                if T not in index:
                    if len(index) >= MAX_DFA_STATES:
                        raise Unsupported("automaton too large")
                    index[T] = len(index)
                    work.append(T)
                cache[key] = index[T]
            row[c] = cache[key]
        trans.append(row)
        accept.append(end in S)
    # rows were appended in index order because work is FIFO and index grows in order
    return DFA(trans, accept)


# ---------------------------------------------------------------- DFA
class DFA:
    """Complete DFA over SIGMA; state 0 is the start."""

    def __init__(self, trans, accept):
        self.trans, self.accept = trans, accept

    def accepts(self, s: str) -> bool:
        q = 0
        for ch in s:
            i = IDX.get(ch)
            if i is None:
                return False
            q = self.trans[q][i]
        return self.accept[q]

    def complement(self):
        return DFA(self.trans, [not a for a in self.accept])

    def product(self, other, op):
        index, trans, accept, work = {(0, 0): 0}, [], [], [(0, 0)]
        while work:
            a, b = work.pop(0)
            row = []
            for c in range(N):
                pair = (self.trans[a][c], other.trans[b][c])
                if pair not in index:
                    index[pair] = len(index)
                    work.append(pair)
                row.append(index[pair])
            trans.append(row)
            accept.append(op(self.accept[a], other.accept[b]))
        return DFA(trans, accept)

    def intersect(self, other):
        return self.product(other, lambda x, y: x and y)

    def equivalent(self, other) -> bool:
        seen, work = {(0, 0)}, [(0, 0)]
        while work:
            a, b = work.pop()
            if self.accept[a] != other.accept[b]:
                return False
            ra, rb = self.trans[a], other.trans[b]
            for c in range(N):
                pair = (ra[c], rb[c])
                if pair not in seen:
                    seen.add(pair)
                    work.append(pair)
        return True

    def live(self):
        rev = [set() for _ in self.trans]
        for q, row in enumerate(self.trans):
            for t in row:
                rev[t].add(q)
        live = {q for q, a in enumerate(self.accept) if a}
        work = list(live)
        while work:
            q = work.pop()
            for p in rev[q]:
                if p not in live:
                    live.add(p)
                    work.append(p)
        return live

    def is_empty(self):
        return 0 not in self.live()

    def finite_strings(self, limit=1000):
        """All accepted strings if the language is finite and has at most `limit`
        strings, else None. Empty language gives []."""
        live = self.live()
        if 0 not in live:
            return []
        out = []
        # a cycle among live states means infinitely many strings
        state = {}

        def dfs(q, prefix):
            if len(out) > limit:
                return False
            state[q] = 1
            if self.accept[q]:
                out.append(prefix)
            for c, t in enumerate(self.trans[q]):
                if t in live:
                    if state.get(t) == 1:
                        return False
                    if not dfs(t, prefix + SIGMA_CHARS[c]):
                        return False
            state[q] = 0
            return True

        ok = dfs(0, "")
        return out if ok and len(out) <= limit else None

    def sample(self, n, rng: random.Random, max_len=30, stop=0.2):
        live = self.live()
        if 0 not in live:
            return []
        moves = [[c for c, t in enumerate(row) if t in live] for row in self.trans]
        out = []
        for _ in range(n * 3):
            q, chars = 0, []
            while len(chars) <= max_len:
                if self.accept[q] and (not moves[q] or rng.random() < stop):
                    out.append("".join(chars))
                    break
                if not moves[q]:
                    break
                c = rng.choice(moves[q])
                chars.append(SIGMA_CHARS[c])
                q = self.trans[q][c]
            if len(out) >= n:
                break
        return out


def _single(mask):
    nfa = NFA()
    return determinize(nfa, nfa.chars(mask))


SIGMA_STAR = DFA([[0] * N], [True])


# ---------------------------------------------------------------- Python regex -> DFA
_DIGIT = mask_of(str.isdigit)
_WORD = mask_of(lambda c: c.isalnum() or c == "_")
_SPACE = 0  # no whitespace in SIGMA
_CATEGORY = {
    C.CATEGORY_DIGIT: _DIGIT, C.CATEGORY_NOT_DIGIT: FULL & ~_DIGIT,
    C.CATEGORY_WORD: _WORD, C.CATEGORY_NOT_WORD: FULL & ~_WORD,
    C.CATEGORY_SPACE: _SPACE, C.CATEGORY_NOT_SPACE: FULL,
}


def _in_mask(items):
    neg, m = False, 0
    for op, av in items:
        if op is C.NEGATE:
            neg = True
        elif op is C.LITERAL:
            m |= mask_chars({chr(av)})
        elif op is C.RANGE:
            lo, hi = av
            m |= mask_of(lambda ch: lo <= ord(ch) <= hi)
        elif op is C.CATEGORY:
            if av not in _CATEGORY:
                raise Unsupported(f"category {av}")
            m |= _CATEGORY[av]
        else:
            raise Unsupported(f"class item {op}")
    return (FULL & ~m) if neg else m


_START = (C.AT_BEGINNING, C.AT_BEGINNING_STRING)
_END = (C.AT_END, C.AT_END_STRING)


def _build(nfa, items, at_start, at_end):
    """Fragment for a sequence of parser items. at_start/at_end: whether this
    sequence necessarily starts/ends at the string's start/end."""
    items = list(items)
    frags = []
    for i, (op, av) in enumerate(items):
        first, last = i == 0, i == len(items) - 1
        s_ok, e_ok = at_start and first, at_end and last
        if op is C.LITERAL:
            frags.append(nfa.chars(mask_chars({chr(av)})))
        elif op is C.NOT_LITERAL:
            frags.append(nfa.chars(FULL & ~mask_chars({chr(av)})))
        elif op is C.ANY:
            frags.append(nfa.chars(FULL))
        elif op is C.IN:
            frags.append(nfa.chars(_in_mask(av)))
        elif op is C.BRANCH:
            frags.append(nfa.alt([_build(nfa, b, s_ok, e_ok) for b in av[1]]))
        elif op is C.SUBPATTERN:
            _group, add_flags, del_flags, sub = av
            if add_flags or del_flags:
                raise Unsupported("inline flags")
            frags.append(_build(nfa, sub, s_ok, e_ok))
        elif op is C.ATOMIC_GROUP:
            frags.append(_build(nfa, av, s_ok, e_ok))
        elif op in (C.MAX_REPEAT, C.MIN_REPEAT, C.POSSESSIVE_REPEAT):
            lo, hi, sub = av
            hi = None if hi == C.MAXREPEAT else hi
            frags.append(nfa.repeat(lambda: _build(nfa, sub, False, False), lo, hi))
        elif op is C.AT:
            if av in _START and s_ok:
                continue
            if av in _END and e_ok:
                continue
            raise Unsupported("anchor or boundary inside the pattern")
        else:
            raise Unsupported(f"unsupported construct {op}")
    return nfa.cat(frags)


def _seq_dfa(items, at_start, at_end):
    nfa = NFA()
    return determinize(nfa, _build(nfa, items, at_start, at_end))


def regex_dfa(pattern: str) -> DFA:
    """DFA of the strings in SIGMA* that re.fullmatch(pattern, s) accepts."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # "possible nested set" notices
            parsed = P.parse(pattern)
    except Exception as e:
        raise Unsupported(f"parse error: {e}") from e
    if parsed.state.flags & (re.IGNORECASE | re.MULTILINE | re.DOTALL | re.LOCALE):
        raise Unsupported("flags")
    items = list(parsed)
    # leading anchors may come before or between leading lookaheads
    conds = []
    while items and (items[0][0] in (C.ASSERT, C.ASSERT_NOT) or
                     (items[0][0] is C.AT and items[0][1] in _START)):
        op, av = items.pop(0)
        if op is C.AT:
            continue
        direction, body = av
        if direction != 1:
            raise Unsupported("lookbehind")
        body = list(body)
        while body and body[0][0] is C.AT and body[0][1] in _START:
            body.pop(0)
        exact = bool(body) and body[-1][0] is C.AT and body[-1][1] in _END
        d = _seq_dfa(body, True, exact)
        if not exact:
            nfa = NFA()
            d = determinize(nfa, nfa.cat([nfa.embed(d), nfa.star(nfa.chars(FULL))]))
        conds.append(d.complement() if op is C.ASSERT_NOT else d)
    d = _seq_dfa(items, True, True)
    for c in conds:
        d = d.intersect(c)
    return d


# ---------------------------------------------------------------- DSL -> DFA (gold)
_DSL_CLASS = {
    "<num>": _DIGIT,
    "<let>": mask_of(str.isalpha),
    "<low>": mask_of(str.islower),
    "<cap>": mask_of(str.isupper),
    "<spec>": mask_chars(set(SPECIAL)),
    "<any>": FULL,
}


def _dsl(nfa, node):
    if node[0] == "leaf":
        t = node[1]
        if t in _DSL_CLASS:
            return nfa.chars(_DSL_CLASS[t])
        return nfa.cat([nfa.chars(mask_chars({ch})) for ch in t[1:-1]])
    op, kids, prm = node
    any_star = lambda: nfa.star(nfa.chars(FULL))  # noqa: E731
    if op == "const":
        return _dsl(nfa, kids[0])
    if op == "concat":
        return nfa.cat([_dsl(nfa, kids[0]), _dsl(nfa, kids[1])])
    if op == "or":
        return nfa.alt([_dsl(nfa, kids[0]), _dsl(nfa, kids[1])])
    if op == "and":
        return nfa.embed(dsl_dfa_node(kids[0]).intersect(dsl_dfa_node(kids[1])))
    if op == "not":
        return nfa.embed(dsl_dfa_node(kids[0]).complement())
    if op == "notcc":
        sub = dsl_dfa_node(kids[0])
        m = mask_of(lambda ch: not sub.accepts(ch))
        return nfa.chars(m)
    if op == "star":
        return nfa.star(_dsl(nfa, kids[0]))
    if op == "optional":
        return nfa.alt([_dsl(nfa, kids[0]), nfa.empty()])
    if op == "startwith":
        return nfa.cat([_dsl(nfa, kids[0]), any_star()])
    if op == "endwith":
        return nfa.cat([any_star(), _dsl(nfa, kids[0])])
    if op == "contain":
        return nfa.cat([any_star(), _dsl(nfa, kids[0]), any_star()])
    if op == "repeat":
        return nfa.repeat(lambda: _dsl(nfa, kids[0]), prm[0], prm[0])
    if op == "repeatatleast":
        return nfa.repeat(lambda: _dsl(nfa, kids[0]), prm[0], None)
    if op == "repeatrange":
        return nfa.repeat(lambda: _dsl(nfa, kids[0]), prm[0], prm[1])
    raise ValueError(f"unknown DSL operator {op}")


def dsl_dfa_node(node) -> DFA:
    nfa = NFA()
    return determinize(nfa, _dsl(nfa, node))
