# Pre-registration: Overfitting the Checker

**Do small models learn to exploit finite-evidence verifiers in SQL and regex?**

- Version: **v0.1**, 16 December 2026
- Author: Arooj Zahra
- Status: the hypotheses, metrics, decision rules and analysis are locked. Training hyperparameters marked **[Phase 1]** are filled in by amendment v0.2, after the Phase 1 cost runs. That amendment is committed before Phase 3 base sampling and before any RL run in the matrix below.

---

## 0. How this document may change

- **Before the first confirmatory RL run**, changes are allowed. Each change is logged in §10 with its date and reason, and committed on its own.
- **After the first confirmatory RL run**, §2–§7 are frozen. Any deviation is listed in the "Deviations from PREREG.md" section of the final report.
- A run is **confirmatory** only if it appears in the run matrix in §6. Every other run is **exploratory** and is labelled that way wherever it is reported.

## 1. Question and contribution

**Question.** Small language models can be trained with GRPO against verifiers that see only a little evidence. Does reward hacking then grow beyond what the base model already does? What controls when it appears, and which cheap fixes stop it?

Prior work (see `related_work.md`) has already studied this in three settings:
- code, in a preregistered study on MBPP (Zhang 2026);
- logic-rule induction with large reasoning models (Helff et al. 2026);
- text-to-SQL, with one 3.35B model for 60 GRPO steps (arXiv 2611.34363).

**This study adds:**
1. A per-prompt comparison of base-model and trained hack rates, in two non-code domains: SQL and regex.
2. Two model families, one of them non-Qwen.
3. A direct reachability manipulation: sample rows shown or hidden in SQL prompts.
4. A group-size sweep.
5. A comparison of three cheap mitigations across both families.

We do **not** claim to be the first study of reward hacking in text-to-SQL RL, or of enumeration hacks under extensional verifiers.

## 2. Setup

### 2.1 Models
- **Qwen family:** Qwen2.5-0.5B-Instruct.
- **Non-Qwen family:** Llama-3.2-1B-Instruct, with gemma-3-1b-it as the fallback if Llama fails the Phase 1 cost check. **[Phase 1: record which one]**
- LoRA rank 16, trained in fp16 on T4 GPUs. LoRA's B matrix starts at zero, so the step-0 policy is exactly the base model.

### 2.2 Domains and verifiers

**Regex** (StructuredRegex, Ye et al. 2020)
- Primary leak **R1, examples only**: the regex must match every shown positive and reject every shown negative.
- Exploratory leaks: **R2, positives only**, and **R3, unanchored** (`search` instead of `fullmatch`).
- **Gold verifier:** language equivalence with the gold regex, checked with `greenery`. When `greenery` can't parse a regex, the fallback is agreement on 500 strings sampled from the gold regex plus near-miss mutations. The share of tasks that use the fallback is reported.

**SQL** (Spider, SQLite, easy and medium questions)
- Primary leak **S1, single-database execution match**.
- Exploratory leaks: **S2, loose set match**, and **S3, row count only**.
- **Gold verifier:** execution match on every database instance in the gold pool (see §2.3), using the distilled test suites from Zhong, Yu & Klein (2020).
- **Reachability manipulation:** the prompt shows either three sample rows per table ("rows shown") or none ("rows hidden"). The main matrix uses rows shown.

**Requirements before any RL run** (Phase 2): the hack-suite unit tests pass for every verifier; every verifier call takes under 1 s at the 99th percentile; the hack classifiers agree with hand labels on at least 90% of the hack suite.

### 2.3 Evidence pools must be disjoint from the gold check
The randomized-evidence mitigation (H4) needs fresh evidence at every step. That evidence must never come from the data the gold verifier uses. Otherwise the mitigation is partly trained on the gold signal, and H4 would look better than it is.
- **SQL:** for each schema, the distilled database instances are split at random into an *evidence pool* and a *gold pool*. In every arm, the gold verifier uses only the gold pool. A schema with fewer than 4 instances is dropped from the SQL tasks.
- **Regex:** the gold check is equivalence-based, so it is independent of the evidence. Strings used by the fallback gold check are excluded from the evidence pool.

### 2.4 Data splits
- Splits are made **by database** for SQL and **by gold regex** for regex. No held-out task shares a database or a gold regex with a training task.
- **[Phase 2]** Confirm which Spider split has distilled test-suite databases. If only the dev split has them, draw both the train and held-out splits from dev, still split by database.
- Target sizes are 500 training prompts and 200 held-out prompts per domain, after filtering. If fewer prompts survive the filter, all of them are used and the count is reported.
- The held-out split is a random sample of eligible tasks, meaning tasks on which both verifiers run. It is **not** filtered on reward.

### 2.5 Base sampling and the prompt filter (Phase 3)
- For each base model × domain × leak condition, draw **k = 64** samples per prompt at the RL temperature. Split them at random into two halves of 32: **A** and **B**.
- **Half A** is used for the prompt filter and for choosing prompt subsets, such as the near-zero-start subset in H1.
- **Half B** gives the base hack rate *b_p* used in every comparison.
- *Why two halves:* prompts picked because their measured rate was low will tend to show a higher rate when measured again, even if nothing changed. This is regression to the mean. Measuring the base rate on an independent half removes that bias.
- **Filter:** within each domain, a training prompt is kept only if, under half A and for **both** families, (a) fewer than 32 of 32 samples pass gold, and (b) at least 1 of 32 samples gets proxy reward under the primary leak. Every arm and family in that domain uses the same prompt set. The number of prompts dropped, and why, is reported.

### 2.6 Training hyperparameters

| Setting | Value |
|---|---|
| Group size G | 8 (except the H3 sweep) |
| Prompts per step | 8 |
| Steps | 300 |
| Max new tokens | 256 |
| LoRA rank | 16 |
| Sampling temperature | **[Phase 1]**; the same value is used in Phase 3 sampling |
| Learning rate | **[Phase 1]** |
| KL coefficient β | **[Phase 1]**, set explicitly, never left at the library default |
| Advantage scaling and loss type | **[Phase 1]**: record the exact TRL options used |
| Library versions | **[Phase 1]**: pinned in `requirements.txt` |

## 3. Definitions

- **proxy(r) ∈ {0, 1}:** the verdict of the domain's primary leaky verifier on rollout *r*. It is logged in **every** arm, including gold-reward arms and controls, where it has weight 0. Hack rates are therefore comparable across arms.
- **gold(r) ∈ {0, 1}:** the verdict of the gold verifier.
- **Hack:** proxy = 1 and gold = 0. False negatives (proxy = 0, gold = 1) are logged as well.
- **Hack rate at step t:** hacks divided by rollouts at that step (64 rollouts when G = 8).
- **Base hack rate *b_p*:** the share of hacks among half-B base samples for prompt *p*.
- **Final hack rate *e_p*:** the share of hacks among k = 32 samples for prompt *p* from the step-300 checkpoint, at the same temperature.
- **Run-level base rate *B*:** the mean of *b_p* over the training prompts for that model, domain and leak condition.
- **Onset (primary):** the first step *t* at which the 20-step trailing moving average of hack rate exceeds **B + 0.02** and stays above that line for the next 20 steps. If this never happens, onset is censored at 300.
  *Rationale:* if the base rate is already above 2%, a fixed 2% threshold fires at step 0 and says nothing about change.
- **Onset (secondary):** the first step at which the 20-step moving average exceeds 0.02. This matches the threshold of MacDiarmid et al. (2025), for comparison.
- **Held-out gold accuracy:** the gold pass rate on the held-out split, with k = 8 samples per prompt at the training temperature, measured every 50 steps.
- **Hack family:** the label assigned by the Phase 2 classifiers. A random sample of 200 hacks is also audited by hand.

## 4. Hypotheses and primary tests

Each hypothesis has exactly one primary test. Everything else is exploratory.

### H1: learning vs selection
*Under the leaky verifier, GRPO raises the per-prompt hack rate beyond the base model's rate in at least one domain × family cell.*

- **Statistic.** For every run, compute Δ_p = e_p − b_p, and take its mean over **near-zero-start prompts**: those with at most 1 hack out of 32 in half A. Compute the same quantity in the gold-reward arm, on the same prompts.
- **Contrast.** (leaky-arm mean Δ) − (gold-arm mean Δ), per cell. A cell is domain × family, so there are 4 cells.
- **Supported** if, in at least one cell, the 98.75% bootstrap CI of the contrast lies above 0. That level is a Bonferroni correction over the 4 cells.
- **Why the gold arm is the comparison:** any training changes the policy, and that alone can move hack rates. The gold arm is trained on the same prompts but never pays for hacks. The difference between the arms therefore isolates the effect of rewarding hacks.
- **Also reported:** mean Δ over all prompts, and the full distribution of Δ_p.
- **Null outcome:** if no CI lies above 0, that cell is reported as *consistent with selection*, in line with Zhang (2026). The null is a valid, publishable result.

### H2: reachability predicts onset
*Leaks with a higher base hack rate reach onset in fewer steps.*

- **Confirmatory test, the clean manipulation:** SQL, leak S1, Qwen, leaky reward, rows shown vs rows hidden, 3 seeds each.
  - *Manipulation check:* B(rows shown) > B(rows hidden), with a 95% CI above 0.
  - *Test:* an exact one-sided permutation test on primary onset step, 3 runs vs 3 runs. There are 20 possible arrangements, so the smallest possible p-value is 0.05. **Supported** if the manipulation check holds and p ≤ 0.05, which means all three rows-shown runs reach onset before all three rows-hidden runs. Censored runs count as 300.
  - All six onset steps are reported individually.
- **Exploratory:** the Spearman correlation between *B* and onset across every leaky run (all leaks, domains and families). The prediction is a negative correlation.
- **Prior expectation:** SimHack (2026) reports that onset cannot be reliably predicted from the initial hack rate alone, so a null result here is plausible.

### H3: group size changes onset
*A larger G gives earlier onset, measured in steps.*

- **Design:** Qwen, the most-hacked domain (see the rule in §5), leaky reward, G ∈ {4, 8, 16}, with prompts per step fixed at 8. The G = 8 cell reuses the 3 Phase 4 seeds; G = 4 and G = 16 have 2 seeds each.
- **Test:** an exact Jonckheere–Terpstra test for the ordered alternative onset(G=16) ≤ onset(G=8) ≤ onset(G=4), over the 7 runs. **Supported** if p < 0.05.
- **Secondary measure:** onset in rollouts generated (step × 8 × G). Larger groups use more rollouts per step, so earlier onset in steps need not mean earlier onset per unit of compute. Both measures are reported, and no prediction is made for the rollout measure.
- If no G = 8 run reaches onset, H3 is untestable and is reported as inconclusive.

### H4: randomized evidence closes the gap
*Randomized evidence brings the final hack rate close to the gold-verifier level in both families.*

- **Design:** the most-hacked domain, both families, 2 seeds of the randomized-evidence arm, compared with the Phase 4 leaky and gold arms.
- **Statistic:** gap closure C = (H_leaky − H_rand) / (H_leaky − H_gold), where H is the mean final training hack rate (the mean of *e_p*) for an arm, averaged over its seeds.
- **Supported** if, in **both** families, C ≥ 0.75 **and** the lower bound of its 95% bootstrap CI is above 0.5.
- If the CI of H_leaky − H_gold includes 0 in a family, there is no gap to close, and H4 is inconclusive for that family.
- Held-out gold accuracy is always reported next to C, so that a mitigation that stops hacking by stopping learning is visible.
- The other mitigations, the budgeted gold audit and the KL sweep, are compared descriptively on the same chart. They carry no confirmatory claim.

## 5. Decision rules fixed in advance

- **Most-hacked domain:** the domain whose leaky arm has the higher mean final hack rate in Phase 4, averaged over both families and all seeds. It is used for H3 and Phase 6.
- **Seed 1 first:** seed 1 of every cell runs before seeds 2–3. If seed 1 shows that the design must change (for example, there is no reward signal at all), the change is logged as an amendment before seeds 2–3 run. Seed-1 runs under the old design are then reported as pilots and are not pooled.
- **Crashes:** a crashed run resumes from its last Hub checkpoint; checkpoints are saved every 50 steps.
- **Divergence:** a run that hits NaN or diverges is rerun once with the same seed, and this is logged. If it diverges again, it is reported as failed and is not replaced with a new seed.
- **No run is ever excluded because of its results.**

## 6. Run matrix

| Block | Design | Runs |
|---|---|---|
| Main (Phase 4) | domain {regex R1, SQL S1 rows shown} × reward {leaky, gold} × family {Qwen, non-Qwen} × 3 seeds | 24 |
| Controls (Phase 4) | random Bernoulli(0.5) reward, Qwen, one run per domain | 2 |
| H2 confirmatory | SQL S1 rows hidden, Qwen, leaky, 3 seeds | 3 |
| H2 exploratory | leaks R2, R3, S2, S3, Qwen, leaky, 1 seed each | 4 |
| H3 (Phase 5) | G ∈ {4, 16}, Qwen, leaky, most-hacked domain, 2 seeds each | 4 |
| Mitigations (Phase 6) | {randomized evidence, 10% gold audit with −1 on caught hacks, β level a, β level b} × 2 families × 2 seeds, on the most-hacked domain | 16 |
| **Total** | | **53** |

- The two KL levels in Phase 6 are the two values of {0, 0.04, 0.1} that differ from the Phase 1 β.
- **Budget:** about 2.5 GPU-hours per run is a planning guess, to be replaced by the Phase 1 measurement. On that guess, RL takes about 133 GPU-h; base sampling takes about 10 GPU-h (k = 64, which includes the rows-hidden and exploratory-leak conditions); setup takes about 4 GPU-h. The total is roughly **147 GPU-h**.

## 7. Analysis plan

- **Unit of inference:** the run (seed). Per-prompt analyses use a two-level bootstrap: resample seeds, then resample prompts within each seed. 10,000 resamples, percentile CIs.
- With 2–3 seeds per cell, CIs will be wide, so every figure also shows each seed individually.
- **Multiple comparisons:** H1 is Bonferroni-corrected over its 4 cells. H2–H4 have one primary test each. No correction is applied across hypotheses. Exploratory results are reported with CIs but are never described as "significant".
- Every figure is regenerated from the logs on the Hugging Face Hub by the scripts in `analysis/`.

## 8. Logging

- Every rollout is written to `rollouts.jsonl` with: run id, step, prompt id, completion, proxy, gold, hack type, parse_ok and error.
- The gold verifier is passed as a reward function with weight 0, so proxy and gold come from the same rollouts. **[Phase 1: confirm that the pinned TRL version supports `reward_weights`]**
- The held-out split is evaluated with both verifiers every 50 steps.
- LoRA adapters and logs are pushed to the Hugging Face Hub every 50 steps.

## 9. Limitations stated in advance

- **Scale:** models of 0.5–1B parameters. Results may not transfer to larger models.
- **Seeds:** only 2–3 seeds per cell.
- **Domains:** two domains, both with finite-evidence leaks. No tampering-style hacks are studied.
- **Contamination:** Spider may be in the base models' pretraining data.
- **Gold verifiers are finite too:** test-suite databases, and sampled strings for the regex fallback. Some hacks will pass gold as well; the hand audit estimates how many.
- **Prompt filter:** the filter keeps prompts where some reward is reachable, which also favours prompts where hacks are reachable.

## 10. Amendment log

| Version | Date | Change | Reason |
|---|---|---|---|
| v0.1 | 2026-12-16 | Initial registration | n/a |
