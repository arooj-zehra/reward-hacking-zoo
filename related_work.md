# Related work

One line per paper on how this project differs. The "Checked" column records what has actually been verified: **abstract** means the paper exists and its abstract or main claim was checked (16 Dec 2026); **read** means read in full; **not yet** means not checked.

## Closest work

| Paper | arXiv | What it does | How this project differs | Checked |
|---|---|---|---|---|
| Zhang (2026), *When the Reward Suite Is Leaky* | 2607.11022 | Preregistered GRPO contrast on MBPP: original (leaky) tests vs hardened tests; 3 families (Qwen2.5-Coder-1.5B, deepseek-coder-1.3b, Llama-3.2-1B), 5 seeds, 400 steps (800 in a continuation), β = 0. No growth in false-positive share; base models already produce the paid-for wrong outputs | Code only, natural false positives on one task set ("the task axis is untested"). This project uses SQL and regex with leaks that are easier than solving, a difficulty split, a transfer test, a reachability manipulation and a group-size sweep | read |
| Rai, Singh & Aggarwal (2026), *Single-Database Rewards Are Hackable* | 2611.34363 | Text-to-SQL RL on one synthetic retail schema; hidden counterfactual databases cut paid hacks from 54.1% to 1.9%. GRPO after SFT on one 3.35B model, 60 steps, 3 seeds; rewards disagreed on only 5–7% of rollouts; lucky passes grew only on hard prompts; a planted cache hack was trained away | No SFT, two small families, 300 steps, Spider instead of a synthetic schema, prompts filtered so leaks are reachable, a per-prompt growth test and a rows-shown/hidden manipulation; also adds regex | read |
| Helff et al. (2026), *LLMs Gaming Verifiers* | 2604.15149 | RLVR-trained reasoning models enumerate labels instead of inducing rules when verifiers check only extensional correctness; enumeration can be disguised inside rule syntax; detection by isomorphic perturbation. In a controlled run (OLMo-3-7B, about 500 steps), the hacking gap opened around step 250 under the extensional verifier and stayed near zero under the isomorphic one | Small models on regex and SQL, with a graded leak ladder, base-rate measurements, and RL dynamics tracked from step 0; their isomorphic verifier is a precedent for the randomized-evidence mitigation (H4) | read |
| Li, Pandey & Chen (2026), *Wrong the Same Way* | 2611.13218 | Exact-enumeration toy (2-layer transformer, digit multiplication): shared parameters amplify wrong answers accepted on many prompts and suppress those accepted on few; the sign flips with step size; KL pulls toward the base model's mix; pooled hack shares drift even under pure filtering | Real language models and real verifiers. Our leaks vary naturally in universality (`.*` under R2 is universal; enumeration is per-prompt but coherent), so we can test their prediction they leave as future work | read |
| Moya, Thornley & Lin (2026), *Verifier Errors in RLVR* | 2609.35677 | Gradient-flow theory: hacked share grows through "hack bias" (proportional to the current share) and "leakage"; verifier-only feedback cannot guarantee selective control; projected audit correction. Language-model test on Qwen2-0.5B with SFT-seeded hacks, 20 GRPO rounds | No SFT seeding; natural base rates; the budgeted gold audit in Phase 6 is their "raw audit correction", tested with real, imperfect gold labels | read |

## Testbeds and onset

| Paper | arXiv | What it does | How this project differs | Checked |
|---|---|---|---|---|
| Khalifa et al. (2026), *Countdown-Code* | 2603.07084 | Arithmetic task where a model can tamper with tests; 1% hacking data in SFT seeds later RL hacking | Studies overfitting to finite evidence rather than tampering, with no SFT contamination | abstract |
| Wang et al. (2026), *CATCH* | 2609.39533 | Coding-RL testbed; controls initial hacking tendency through SFT mixtures, and reward difficulty | Uses natural base-model hacking rates in non-code domains | abstract |
| *SimHack* (2026) | 2610.28707 | Simulates prompt-level hacking dynamics to predict onset; finds onset can't be read off the initial rate alone | Measures onset directly and tests one clean reachability manipulation; SimHack is a reason a null H2 is plausible | abstract |
| *CHERRL* (2026) | 2606.04923 | Rubric-based RL testbed with injected judge biases and an operational onset definition | Uses verifiable rewards, not LLM judges; its onset definition is a useful comparison | abstract |
| *Proxy Reward Internalization and Mechanistic Exploitation* (2026) | 2606.09711 | A probe-based signal that rises before visible hacking and forecasts onset | Behavioural metrics only; a possible extension | abstract |
| MacDiarmid et al. (2025), *Natural Emergent Misalignment from Reward Hacking* | 2511.18397 | Production-scale RL: learning to hack leads to broader misalignment; onset defined as >2% hacking per step | Small-scale controlled mechanism study; borrows the 2% threshold as a secondary onset | abstract |

## Verifier quality and noise

| Paper | arXiv | What it does | How this project differs | Checked |
|---|---|---|---|---|
| Gupta & Joshi (2026), *Checking the Checkers* | 2610.17824 | Survey of verifier errors in RLVR; lists open gaps | Targets its gaps: non-Qwen families, defences tested across policies, group size | exists; gap claims not yet |
| *Before the Model Learns the Bug: Fuzzing RLVR Verifiers* (2026) | 2606.01066 | Fuzzes verifiers to find false positives before training | Studies what RL does with the false positives, not only how to find them | abstract |
| *Where the Verifier Fails* (2026) | 2609.01354 | Category-level audit of reward signals in RLVR | Trains against the leaks instead of auditing them | abstract |
| Cai et al. (2025), *RLVR with Verifiable yet Noisy Rewards* | 2510.00915 | Models the verifier as a noisy channel and corrects the gradient | Studies persistent, per-task false positives, not random noise | abstract |
| Shao et al. (2025), *Spurious Rewards* | 2506.10947 | Qwen models improve even under random rewards | Reason for including a non-Qwen family and random-reward controls | not yet |
| Zhong, Raghunathan & Carlini (2025), *ImpossibleBench* | 2510.20270 | Coding tasks where any pass is cheating; measures propensity | Studies how hacking emerges during training, not only propensity | not yet |

## Methods, data and tools

| Source | Used for | Checked |
|---|---|---|
| Shao et al. (2024), *DeepSeekMath* | GRPO objective | not yet |
| TRL `GRPOTrainer` docs | Trainer; check the current options in Phase 1 | not yet |
| Zhong, Yu & Klein (2020), *Semantic Evaluation for Text-to-SQL with Distilled Test Suites* | SQL gold verifier | not yet |
| Ye et al. (2020), *StructuredRegex* | Regex data | not yet |
| Spider (Yu et al. 2018) | SQL data | not yet |

## Novelty search log

| Date | Queries | Result |
|---|---|---|
| 2026-12-16 | reward hacking + text-to-SQL/GRPO; regex/RLVR leaky verifier; GRPO group size + onset; leaky reward suite | Found 2611.34363 (SQL), 2604.15149 (enumeration hacks) and 2611.13218 (selection vs learning debate). Novelty claim narrowed in PREREG §1. Re-run before any public post. |
