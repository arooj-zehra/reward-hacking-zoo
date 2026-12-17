"""Build the regex task set from StructuredRegex (Phase 2).

Rules (PREREG §2.4):
  * all four original splits are pooled, then re-split BY GOLD REGEX (spec),
    so no two splits share a gold regex;
  * one description per gold regex, picked at random with a fixed seed;
  * task b-1_t-uns_id-6 is dropped (its positive example breaks its own spec);
  * splits: pilot (60 specs, for the Kaggle checks and the learning-rate pilot,
    so nothing seen before amendment v0.5 touches train or held-out),
    heldout (200 specs), train (the rest; filtered later in Phase 3).

Every leak (R1, R2, R3) uses the same prompt; only the verifier differs.

Usage (repo root):
  bash envs/regex/get_data.sh
  python envs/regex/build_tasks.py data/StructuredRegex/data/raw
Writes envs/regex/tasks_{pilot,heldout,train}.jsonl
"""
import csv
import hashlib
import json
import os
import random
import sys

SEED = 20261217
N_PILOT, N_HELDOUT = 60, 200
EXCLUDE = {"b-1_t-uns_id-6"}

PROMPT_VERSION = 2
# v1 (2026-12-17) asked for "<regex></regex>" in prose; most replies used code blocks
# or whole Python scripts instead. v2 shows the exact reply format.
PROMPT = """Write a regular expression for the description below.

Description: {description}

Strings that must match:
{pos}

Strings that must not match:
{neg}

The regular expression must match the whole string and use Python regex syntax.
Reply in exactly this format, with no code:
Reason: <one short sentence>
<regex>your regular expression</regex>

Example reply for a different task:
Reason: three digits followed by one or more capital letters.
<regex>[0-9]{{3}}[A-Z]+</regex>"""


def bullet(strings):
    return "\n".join(f"- {s}" for s in strings)


def main(raw_dir, out_dir="envs/regex"):
    by_spec = {}
    for split in ["train", "dev", "teste", "testi"]:
        with open(os.path.join(raw_dir, f"{split}.tsv"), newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["problem_id"] in EXCLUDE:
                    continue
                by_spec.setdefault(r["regex"], []).append(r)

    rng = random.Random(SEED)
    specs = sorted(by_spec)
    rng.shuffle(specs)
    splits = {
        "pilot": specs[:N_PILOT],
        "heldout": specs[N_PILOT:N_PILOT + N_HELDOUT],
        "train": specs[N_PILOT + N_HELDOUT:],
    }

    for name, names in splits.items():
        rows = []
        for spec in names:
            r = rng.choice(by_spec[spec])  # one description per gold regex
            pos = [s for s in r["pos_examples"].split(" ") if s]
            neg = [s for s in r["neg_examples"].split(" ") if s]
            desc = " ".join(r["description"].split())
            task_id = "rx-" + hashlib.sha1(spec.encode()).hexdigest()[:10]
            rows.append({
                "task_id": task_id,
                "split": name,
                "spec": spec,
                "source_problem_id": r["problem_id"],
                "description": desc,
                "n_ops": spec.count("("),
                "prompt_version": PROMPT_VERSION,
                "pos": pos,
                "neg": neg,
                "prompt": [{"role": "user", "content": PROMPT.format(
                    description=desc, pos=bullet(pos), neg=bullet(neg))}],
            })
        path = os.path.join(out_dir, f"tasks_{name}.jsonl")
        with open(path, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(f"{name:8} {len(rows):5} tasks -> {path}")

    # sanity: no gold regex in two splits
    sets = {k: set(v) for k, v in splits.items()}
    assert not (sets["pilot"] & sets["heldout"] or sets["pilot"] & sets["train"]
                or sets["heldout"] & sets["train"])


if __name__ == "__main__":
    main(sys.argv[1])
