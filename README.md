# Reward-Hacking Zoo

**Overfitting the Checker: do small models learn to exploit finite-evidence verifiers in SQL and regex?**

> Status: **Phase 0, pre-registration.** No results yet. The hypotheses and analysis are fixed in [`PREREG.md`](PREREG.md) before any RL run.

## What this is

This project trains small language models with GRPO (Qwen2.5-1.5B-Instruct and Llama-3.2-3B-Instruct) on two tasks:
- **text-to-SQL** (Spider);
- **regex synthesis** (StructuredRegex).

The reward comes from **leaky verifiers** that see only a little evidence, such as one database or a few example strings. Each run is compared with the same training against a **gold verifier**. The study asks:

1. Is reward hacking **learned** during RL, or **selected** from what the base model already does?
2. Do more reachable leaks get hacked sooner?
3. Does the GRPO group size change when hacking starts?
4. Which cheap mitigations work across both model families?

The "zoo" is the labelled collection of exploits the models find, which will be released as a Hugging Face dataset.

## Layout

```
PREREG.md          hypotheses, metrics, run matrix, analysis (locked)
related_work.md    prior work and how this differs
envs/sql/          SQL tasks and prompts
envs/regex/        regex tasks and prompts
verifiers/         leaky and gold verifiers, hack classifiers
tests/             hack suite: unit tests that the verifiers behave as designed
train/             GRPO training script (config-driven)
configs/           one YAML per run
analysis/          scripts that regenerate every figure from the Hub logs
results/           small CSVs only; large logs and adapters live on the HF Hub
```

Everything runs on free GPUs (Kaggle and Colab T4s). Checkpoints and rollout logs are stored on the Hugging Face Hub.

## Progress

- [ ] Phase 0: literature, novelty search, pre-registration
- [ ] Phase 1: setup and first GRPO run, with a cost table
- [ ] Phase 2: environments, verifiers and hack suite
- [ ] Phase 3: base-model hack rates
- [ ] Phase 4: main RL runs
- [ ] Phase 5: exploit taxonomy and dynamics
- [ ] Phase 6: mitigations
- [ ] Phase 7: write-up and release
