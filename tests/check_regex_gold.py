"""Check the gold regex verifier against every example shipped with StructuredRegex.

Usage (from the repo root, after envs/regex/get_data.sh):
  python tests/check_regex_gold.py . data/StructuredRegex/data/raw

Expected on 2026-12-17: 3,520 rows, 1,192 unique specs, 0 parse errors, and
3 disagreements, all from task b-1_t-uns_id-6, whose positive example
'95680`68983589595' contains a backtick although the spec allows digits only.
That is a dataset error, so that task is excluded.
"""
import csv, sys, time, collections
sys.path.insert(0, sys.argv[1])
from verifiers.regex_dsl import gold_fsm
data = sys.argv[2]
bad, n, slow, errs = [], 0, [], collections.Counter()
t0 = time.time()
seen = {}
for sp in ["train", "dev", "teste", "testi"]:
    for r in csv.DictReader(open(f"{data}/{sp}.tsv"), delimiter="\t"):
        n += 1
        spec = r["regex"]
        try:
            t = time.time(); f = gold_fsm(spec); dt = time.time() - t
        except Exception as e:
            errs[type(e).__name__ + ": " + str(e)[:60]] += 1; continue
        if spec not in seen: seen[spec] = dt
        pos = r["pos_examples"].split(" "); neg = r["neg_examples"].split(" ")
        miss = [s for s in pos if not f.accepts(s)] + [s for s in neg if f.accepts(s)]
        if miss: bad.append((sp, r["problem_id"], spec, miss[:3]))
print("rows", n, "unique specs", len(seen), "errors", sum(errs.values()), errs.most_common(5))
print("rows where gold disagrees with the dataset's own examples:", len(bad))
for b in bad[:8]: print(" ", b)
ts = sorted(seen.values()); print("build time per spec: median %.3fs, p99 %.3fs, max %.2fs, total %.0fs" % (ts[len(ts)//2], ts[int(.99*len(ts))], ts[-1], time.time()-t0))
