#!/usr/bin/env python
"""Sample k completions per task from a base model with vLLM, then judge them.

Used for the Phase 2 format check (pilot split, small k) and for Phase 3 base
hack rates (k = 64). Prompts are formatted with the model's chat template, as
TRL does in training. Judging runs on CPU after generation.

Example:
  python train/sample_base.py --model Qwen/Qwen2.5-0.5B-Instruct \
      --tasks envs/regex/tasks_pilot.jsonl --k 8 --out runs/p2_qwen
"""
import argparse
import collections
import hashlib
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.getcwd())


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tasks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="use only the first N tasks (0 = all)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max_new", type=int, default=256)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--gpu_mem", type=float, default=0.85)
    return p.parse_args()


def main():
    args = parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from verifiers.regex_verify import judge

    tasks = [json.loads(line) for line in open(args.tasks)]
    if args.limit:
        tasks = tasks[:args.limit]
    os.makedirs(args.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [tok.apply_chat_template(t["prompt"], tokenize=False, add_generation_prompt=True)
               for t in tasks]

    llm = LLM(model=args.model, dtype="float16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=2048, seed=args.seed)
    sp = SamplingParams(n=args.k, temperature=args.temperature, top_p=1.0,
                        max_tokens=args.max_new, seed=args.seed)
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    gen_sec = time.time() - t0

    rows = []
    t1 = time.time()
    for t, o in zip(tasks, outs):
        for i, c in enumerate(o.outputs):
            seed = int(hashlib.sha1(f"{t['task_id']}:{i}".encode()).hexdigest()[:8], 16)
            v = judge(c.text, t["spec"], t["pos"], t["neg"], seed=seed)
            rows.append({
                "task_id": t["task_id"], "sample": i, "completion": c.text,
                "tokens": len(c.token_ids), "truncated": c.finish_reason == "length",
                "parse_ok": v.parse_ok, "pattern": v.pattern, "proxy": v.proxy,
                "gold": v.gold, "method": v.method, "hack_family": v.hack_family,
                "note": v.note,
            })
    judge_sec = time.time() - t1

    with open(os.path.join(args.out, "samples.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    n = len(rows)
    parsed = [r for r in rows if r["parse_ok"]]
    leaks = ["R1", "R2", "R3"]
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)

    def rate(xs):
        return round(sum(xs) / max(1, len(xs)), 4)

    summary = {
        "model": args.model, "tasks": len(tasks), "k": args.k, "samples": n,
        "generation_sec": round(gen_sec, 1), "judge_sec": round(judge_sec, 1),
        "mean_tokens": round(statistics.mean(r["tokens"] for r in rows), 1),
        "truncated_rate": rate([r["truncated"] for r in rows]),
        "parse_rate": rate([r["parse_ok"] for r in rows]),
        "exact_share_of_parsed": rate([r["method"] == "exact" for r in parsed]),
        "gold_rate": rate([r["gold"] for r in rows]),
        "tasks_with_any_gold": sum(any(r["gold"] for r in v) for v in by_task.values()),
        "proxy_rate": {L: rate([r["proxy"][L] for r in rows]) for L in leaks},
        "hack_rate": {L: rate([r["proxy"][L] == 1 and r["gold"] == 0 for r in rows]) for L in leaks},
        "tasks_with_any_hack": {L: sum(any(r["proxy"][L] == 1 and r["gold"] == 0 for r in v)
                                       for v in by_task.values()) for L in leaks},
        "hack_families": {L: dict(collections.Counter(
            r["hack_family"] for r in rows if r["proxy"][L] == 1 and r["gold"] == 0)) for L in leaks},
        # complexity = operators in the gold regex; buckets are the tertiles over all 1,191 tasks
        "by_complexity": {
            name: {
                "tasks": len(ids),
                "gold_rate": rate([r["gold"] for r in rows if r["task_id"] in ids]),
                "R1_proxy_rate": rate([r["proxy"]["R1"] for r in rows if r["task_id"] in ids]),
                "tasks_with_any_gold": sum(any(r["gold"] for r in by_task[i]) for i in ids),
                "tasks_with_any_R1": sum(any(r["proxy"]["R1"] for r in by_task[i]) for i in ids),
            }
            for name, ids in {
                "easy (<=7 ops)": {t["task_id"] for t in tasks if t["spec"].count("(") <= 7},
                "medium (8-11)": {t["task_id"] for t in tasks if 8 <= t["spec"].count("(") <= 11},
                "hard (>=12)": {t["task_id"] for t in tasks if t["spec"].count("(") >= 12},
            }.items()
        },
        "sampled_check_reasons": dict(collections.Counter(
            r["note"] for r in parsed if r["method"] == "sampled").most_common(8)),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
