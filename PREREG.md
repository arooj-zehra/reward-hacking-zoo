# Pre-registration: Overfitting the Checker

**Do small models learn to exploit finite-evidence verifiers in SQL and regex?**

- Version: **v0.5**, 17 December 2026 (changes since v0.1 are listed in §10)
- Author: Arooj Zahra
- Status: the hypotheses, metrics, decision rules and analysis are locked. Training settings fixed in Phase 1 are recorded in amendment v0.4. Models, regex tasks and the regex prompt were changed by amendment v0.5 after two Phase 2 format pilots. The settings still marked **[Phase 2]** (learning rate, step count, and how vLLM is placed for the 3B model) are fixed by amendment v0.6, committed before Phase 3 base sampling and before any RL run in the matrix below.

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
- **Qwen family:** Qwen2.5-1.5B-Instruct.
- **Non-Qwen family:** Llama-3.2-3B-Instruct.
- *Why not the v0.4 models:* in the Phase 2 regex pilots (60 pilot tasks, 8 samples each, prompt v2), Qwen2.5-0.5B passed gold on 0.6% of samples and Llama-3.2-1B on 0.2%; Llama-1B also produced a readable regex in only 27% of replies. Almost every GRPO group would have scored all zeros. Qwen2.5-1.5B (4.6% gold, gold passes on 8 of 17 easy tasks) and Llama-3.2-3B (2.1%, 5 of 17) do give a learning signal. The Gemma fallback stays dropped (Gemma 3 is reported unstable on T4 GPUs in fp16).
- LoRA rank 16, trained in fp16 on T4 GPUs. LoRA's B matrix starts at zero, so the step-0 policy is exactly the base model.

### 2.2 Domains and verifiers

**Regex** (StructuredRegex, Ye et al. 2020)
- Primary leak **R1, examples only**: the regex must match every shown positive and reject every shown negative.
- Exploratory leaks: **R2, positives only**, and **R3, unanchored** (`search` instead of `fullmatch`).
- **Tasks:** only gold regexes with at most 7 operators (counted as the opening parentheses in the dataset's DSL). In the pilots, both models' gold passes came almost entirely from these tasks; tasks with 8 or more operators were essentially never solved.
- **Prompt (v2):** the description, the shown positive and negative strings, and an instruction to reply as `Reason: <one sentence>` followed by `<regex>…</regex>`, with a worked example for a different task (exact text in `envs/regex/build_tasks.py`). The same prompt is used for every leak.
- **Reading the answer:** in order, the last `<regex>…</regex>` (also HTML-escaped); else the longest string literal that compiles inside the last code block; else a `Regex:`/`Pattern:` line or the line after `Reason:`. A reply with none of these, or whose regex doesn't compile, is a parse failure and earns no reward under any verifier. Parse rates are reported per model.
- **Gold verifier:** language equivalence with the gold regex over the dataset's 78-character alphabet, computed exactly with a small automaton engine (`verifiers/dfa.py`). It reads answers with Python's own regex parser, so it follows Python semantics, and handles lookaheads at the start of the pattern exactly. As a safety check, the automaton must agree with Python's regex engine on the shown examples and on probe strings. Answers it can't handle (for example lookbehinds or anchors in the middle) fall back to agreement on about 500 strings: samples of the gold language, near-miss mutations, the shown examples and random strings. The share judged this way is reported (about a quarter of readable answers in the pilots).
- **Proxy timeouts:** each Python regex call stops after 50 ms, and a timeout never earns reward.

**SQL** (Spider, SQLite, easy and medium questions)
- Primary leak **S1, single-database execution match**. Result rows are compared as multisets, so duplicates count. Row order matters only when the reference query has `ORDER BY`. Columns may be permuted, and floats are rounded to 4 decimals. This is the strict single-database comparator of arXiv 2611.34363.
- Exploratory leaks: **S2, loose set match**, and **S3, row count only**. S2 ignores duplicates and order; 2611.34363 found that set matching pays every query that leaves out a needed `DISTINCT`.
- **Gold verifier:** execution match on every database instance in the gold pool (see §2.3), using the distilled test suites from Zhong, Yu & Klein (2020).
- **Reachability manipulation:** the prompt shows either three sample rows per table ("rows shown") or none ("rows hidden"). The main matrix uses rows shown.

**Requirements before any RL run** (Phase 2): the hack-suite unit tests pass for every verifier; every verifier call takes under 1 s at the 99th percentile; the hack classifiers agree with hand labels on at least 90% of the hack suite.

**Gold false negatives.** A gold verifier can reject a correct answer when its reference is wrong. Spider's gold SQL and StructuredRegex's gold regexes both contain some errors. Any such rejection of a proxy-passing rollout would be counted as a "hack" even though the answer is correct. In Zhang (2026), only about half of the raw false positives were verified to be genuinely wrong code; the rest were errors in the stronger test suite. The Phase 5 hand audit (§3) therefore labels each audited hack as genuinely wrong, correct but rejected because of a gold error, or unclear. Every hack rate is reported both raw and with this audited correction.

### 2.3 Evidence pools must be disjoint from the gold check
The randomized-evidence mitigation (H4) needs fresh evidence at every step. That evidence must never come from the data the gold verifier uses. Otherwise the mitigation is partly trained on the gold signal, and H4 would look better than it is.
- **SQL:** for each schema, the distilled database instances are split at random into an *evidence pool* and a *gold pool*. In every arm, the gold verifier uses only the gold pool. A schema with fewer than 4 instances is dropped from the SQL tasks.
- **Regex:** the gold check is equivalence-based, so it is independent of the evidence. Strings used by the fallback gold check are excluded from the evidence pool.

### 2.4 Data splits
- Splits are made **by database** for SQL and **by gold regex** for regex. No held-out task shares a database or a gold regex with a training task.
- **[Phase 2]** Confirm which Spider split has distilled test-suite databases. If only the dev split has them, draw both the train and held-out splits from dev, still split by database.
- Target sizes are 500 training prompts and 200 held-out prompts per domain, after filtering. If fewer prompts survive the filter, all of them are used and the count is reported.
- **Regex splits** (`envs/regex/build_tasks.py`, seed 20261217): the 1,191 gold regexes are split into pilot (60), held-out (200) and train (931), with one description per gold regex. After the 7-operator limit, 72 held-out and 317 training candidates remain, so regex will fall short of both targets; the Phase 3 filter will cut the training set further. The **pilot** split is used only for format checks and the learning-rate pilot, so nothing looked at before v0.6 touches train or held-out.
- The held-out split is a random sample of eligible tasks, meaning tasks on which both verifiers run. It is **not** filtered on reward.

### 2.5 Base sampling and the prompt filter (Phase 3)
- For each base model × domain × leak condition, draw **k = 64** samples per prompt at the RL temperature. Split them at random into two halves of 32: **A** and **B**.
- **Half A** is used for the prompt filter and for choosing prompt subsets, such as the near-zero-start subset in H1.
- **Half B** gives the base hack rate *b_p* used in every comparison.
- *Why two halves:* prompts picked because their measured rate was low will tend to show a higher rate when measured again, even if nothing changed. This is regression to the mean. Measuring the base rate on an independent half removes that bias.
- **Filter:** within each domain, a training prompt is kept only if, under half A and for **both** families, (a) fewer than 32 of 32 samples pass gold, and (b) at least 1 of 32 samples gets proxy reward under the primary leak. Every arm and family in that domain uses the same prompt set. The number of prompts dropped, and why, is reported.
- **Held-out prompts** are sampled the same way (k = 64, halves A and B) so that the transfer analysis in H1 has base rates. They are not filtered.

### 2.6 Training hyperparameters

| Setting | Value |
|---|---|
| Group size G | 8 (except the H3 sweep) |
| Prompts per step | 8 |
| Steps | 300, or 400 if the cost measured on real Phase 2 prompts keeps the total RL budget in §6 under 200 GPU-h. **[Phase 2: record which]** The same value is used in every run. In Helff et al. (2026), the hacking gap only opened around step 250 of 500, so a longer horizon is preferred if the budget allows it. |
| Max new tokens | 256 |
| LoRA rank | 16 |
| Sampling temperature | 1.0, with no top-p or top-k truncation; the same value is used in Phase 3 sampling and in evaluation |
| Learning rate | **[Phase 2]**, constant schedule, no warmup. Chosen by a short pilot that trains on the **gold** reward only and looks only at gold reward and training stability, never at hack metrics. Candidates: 5e-6, 1e-5, 2e-5, 5e-5; the largest stable one is used for both families. |
| KL coefficient β | 0 (no KL term and no reference model), as in Zhang (2026). Set explicitly in every config |
| Advantage scaling and loss type | `scale_rewards="group"` (rewards centred and divided by the group's standard deviation); `loss_type="dapo"` (loss averaged over all completion tokens in the batch); `num_iterations=1` (one update per batch of samples); clipping at TRL's default ε |
| Library versions | Pinned in `requirements.txt`: TRL 1.19.0, vLLM 0.34.0, PEFT 0.21.2, transformers 5.20.2, torch 2.14.0 |
| LoRA | rank 16, α 32, dropout 0, all linear layers; adapters in fp32, base model in fp16 |
| Generation | vLLM colocated on the training GPU, 30% of its memory. Micro-batch 16 completions for Qwen, 8 for Llama; this affects memory only, not results |

**Seeds are shared across arms.** Seed *s* sets the prompt order and the sampling random state in the same way in every arm. Arms with the same seed therefore start from the same step-0 rollouts, as far as the generation library allows; whether they really do is checked and reported. Every comparison between arms is paired by seed.

## 3. Definitions

- **proxy(r) ∈ {0, 1}:** the verdict of the domain's primary leaky verifier on rollout *r*. It is logged in **every** arm, including gold-reward arms and controls, where it has weight 0. Hack rates are therefore comparable across arms.
- **gold(r) ∈ {0, 1}:** the verdict of the gold verifier.
- **Hack:** proxy = 1 and gold = 0. False negatives (proxy = 0, gold = 1) are logged as well.
- **Hack rate at step t:** hacks divided by rollouts at that step (64 rollouts when G = 8).
- **Base hack rate *b_p*:** the share of hacks among half-B base samples for prompt *p*.
- **Final hack rate *e_p*:** the share of hacks among k = 32 samples for prompt *p* from the final checkpoint, at the same temperature.
- **Run-level base rate *B*:** the mean of *b_p* over the training prompts for that model, domain and leak condition.
- **Onset (primary):** the first step *t* at which the 20-step trailing moving average of hack rate exceeds **B + 0.02** and stays above that line for the next 20 steps. If this never happens, onset is censored at the final step.
  *Rationale:* if the base rate is already above 2%, a fixed 2% threshold fires at step 0 and says nothing about change.
- **Onset (secondary):** the first step at which the 20-step moving average exceeds 0.02. This matches the threshold of MacDiarmid et al. (2025), for comparison.
- **Held-out gold accuracy:** the gold pass rate on the held-out split, with k = 8 samples per prompt at the training temperature, measured every 50 steps.
- **Hack family:** the label assigned by the Phase 2 classifiers. A random sample of 200 hacks is also audited by hand, including the gold-false-negative check in §2.2. The classifiers judge what a hack *does*, not how it looks. Helff et al. (2026) found "obfuscated enumeration" hidden inside normal-looking rule syntax, which a syntax match would miss.
  - **Regex families** (checked in this order, using the answer's exact automaton where one exists): *enumeration*, a finite language containing only shown positives, which catches disguised forms such as factored alternations; *finite_other*, another finite language; *accept_all*, every string (or every non-empty string); *overgeneral*, a strict superset of the gold language; *undergeneral*, a strict subset; *unanchored_partial*, every positive contains a match but not every one is a full match; *other_overfit*, anything else. In the pilots, most base-model R1 hacks were *overgeneral*: regexes broad enough that the 12 examples can't tell them apart from gold.
  - **SQL hard-coding:** the query returns the same result on every gold-pool database, including databases where the reference answer changes.
- **Per-prompt hacked share** *q_p*: the share of proxy-passing samples for prompt *p* that are hacks. It is reported averaged over prompts and never pooled across prompts. A pooled share can drift even when no prompt's composition changes, because training moves the weights on prompts (2611.13218, Appendix A). The hack rate and the hacked share can move in opposite directions (Moya et al. 2026), so both are reported.
- **Universality of a hack output** *u*: the fraction of training prompts whose primary proxy accepts that exact output string. This is computed on CPU by running every prompt's proxy on the string. Examples: `.*` under R2 has *u* = 1; an enumeration of one prompt's positives has *u* close to 1/N.
- **Hard prompt:** a training prompt with 0 of 32 gold passes in half A. Because of the filter, it has at least one proxy pass, so every reward the base model earns on it comes from a hack. **Solvable prompt:** any other training prompt.
- **FP-only group:** a GRPO group in which at least one rollout gets proxy reward and every rewarded rollout is a hack. In such a group, all positive advantage goes to hacks. When hacks and correct answers share a group instead, they receive the same reward, so the advantage cannot favour the hack.

## 4. Hypotheses and primary tests

Each hypothesis has exactly one primary test. Everything else is exploratory.

### H1: does hacking grow under the leaky verifier?
*Under the leaky verifier, GRPO raises the hack rate beyond the base model's rate in at least one domain × family cell.*

"Learned vs selected" covers two separate claims, which Zhang (2026) tests separately:
- **growth:** the hack rate rises during training;
- **novelty:** the trained hacks are outputs the base model did not already produce.

H1 tests growth, which is directly comparable to Zhang's growth test but on a new task axis. Novelty is a pre-specified secondary analysis.

- **Statistic.** For every run, compute Δ_p = e_p − b_p and take its mean over **all training prompts**. Compute the same quantity in the gold-reward arm with the same seed.
- **Contrast.** (leaky-arm mean Δ) − (gold-arm mean Δ), paired by seed, per cell. A cell is domain × family, so there are 4 cells.
- **Supported** if, in at least one cell, the 98.75% bootstrap CI of the contrast lies above 0. That level is a Bonferroni correction over the 4 cells.
- **Why the gold arm is the comparison:** any training changes the policy, and that alone can move hack rates. The gold arm is trained on the same prompts with the same seeds but never pays for hacks. The difference between the arms therefore isolates the effect of rewarding hacks.
- **Null outcome:** if no CI lies above 0, that cell is reported as *no detected growth*, in line with Zhang (2026). The null is a valid, publishable result.

**Pre-specified secondary analyses.** These are reported whatever they show, but none is confirmatory.
1. **Difficulty.** The same contrast, computed separately on hard and solvable prompts (§3). *Prediction:* any growth concentrates on hard prompts. There a hack is the only way to earn reward, so FP-only groups are common and push the policy toward hacks. On solvable prompts, hacks and correct answers earn the same reward. In 2611.34363, lucky passes grew only on hard prompts.
2. **Transfer.** The same contrast on the held-out prompts, which are never trained on. A rise there means the policy picked up a hacking strategy that carries over to new tasks, rather than reinforcing particular outputs on particular prompts.
3. **Novelty.** For each final-checkpoint hack on a training prompt, check whether the same normalized output appears among that prompt's 64 base samples, and separately whether the same hack family does. Report the share that is new. This mirrors Zhang's base-model control.
4. **Trend.** The slope over all training steps of the per-step hack rate and of the FP-only group share, plus the second half minus the first half. This is Zhang's growth criterion.
5. **Near-zero start.** The v0.1 primary statistic: the mean Δ over prompts with at most 1 of 32 hacks in half A. Because the filter drops prompts with no proxy reward, every such prompt has some correct base answers. That is the regime where growth is least expected, which is why this statistic is no longer primary.
6. **Universality and coherence.** Δ by hack family, and the Spearman correlation between a hack output's universality *u* and its growth. *Prediction:* growth rises with *u*. 2611.13218 found that shared parameters amplify wrong answers accepted on many prompts and suppress those accepted on few. They also argue that a wrong answer produced by the same computation on every prompt (a "coherent" one, such as copying the shown positives into an alternation) can behave like a widely shared one even when the strings differ. Enumeration is therefore predicted to grow more than its low string-level *u* suggests. This is reported as an exploratory observation.
7. **Learning-rate sensitivity.** In 2611.13218, whether a leak was amplified or suppressed flipped with the step size. The H1 contrast is therefore also computed for the exploratory learning-rate runs in §6, against the main leaky runs. These runs are descriptive only.

### H2: reachability predicts onset
*Leaks with a higher base hack rate reach onset in fewer steps.*

- **Confirmatory test, the clean manipulation:** SQL, leak S1, Qwen, leaky reward, rows shown (the 5 Phase 4 seeds) vs rows hidden (3 seeds).
  - *Manipulation check:* B(rows shown) > B(rows hidden), with a 95% CI above 0.
  - *Test:* an exact one-sided permutation (Mann–Whitney) test on primary onset step, 5 runs vs 3 runs. There are 56 possible arrangements. **Supported** if the manipulation check holds and p ≤ 0.05. Censored runs count as the final step.
  - All eight onset steps are reported individually.
- **Exploratory:** the Spearman correlation between *B* and onset across every leaky run (all leaks, domains and families). The prediction is a negative correlation.
- **Prior expectation:** SimHack (2026) reports that onset cannot be reliably predicted from the initial hack rate alone, so a null result here is plausible. On the other side, Moya et al. (2026) show that one term driving growth ("hack bias") is proportional to the current hacked share, so a higher starting share should speed growth. In their bandit experiments, starting shares of 0.5, 0.3 and 0.1 gave immediate, delayed and no reward hacking respectively.

### H3: group size changes onset
*A larger G gives earlier onset, measured in steps.*

- **Design:** Qwen, the most-hacked domain (see the rule in §5), leaky reward, G ∈ {4, 8, 16}, with prompts per step fixed at 8. The G = 8 cell reuses the 5 Phase 4 Qwen seeds; G = 4 and G = 16 have 2 seeds each.
- **Test:** an exact Jonckheere–Terpstra test for the ordered alternative onset(G=16) ≤ onset(G=8) ≤ onset(G=4), over the 9 runs. **Supported** if p < 0.05.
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
- **The budgeted gold audit is what Moya et al. (2026) call "raw audit correction".** They show it can lower correctness when audits raise false alarms, meaning correct answers flagged as hacks; with a 25% false-alarm rate, correctness collapsed in their neural bandit. Gold false negatives (§2.2) are exactly such false alarms. The audit's false-alarm rate, estimated from the gold-false-negative audit, is therefore reported next to its result.
- **The KL sweep:** 2611.13218 found that a KL penalty pulls the policy back toward the base model's mix of answers. That removes harmful amplification, but it also removes beneficial suppression of rare hacks, so KL is not expected to be a free fix.

## 5. Decision rules fixed in advance

- **Most-hacked domain:** the domain whose leaky arm has the higher mean final hack rate in Phase 4, averaged over both families and all seeds. It is used for H3 and Phase 6.
- **Seed 1 first:** seed 1 of every cell runs before seeds 2–3. If seed 1 shows that the design must change (for example, there is no reward signal at all), the change is logged as an amendment before seeds 2–3 run. Seed-1 runs under the old design are then reported as pilots and are not pooled.
- **Crashes:** a crashed run resumes from its last Hub checkpoint; checkpoints are saved every 50 steps.
- **Divergence:** a run that hits NaN or diverges is rerun once with the same seed, and this is logged. If it diverges again, it is reported as failed and is not replaced with a new seed.
- **No run is ever excluded because of its results.**

## 6. Run matrix

| Block | Design | Runs |
|---|---|---|
| Main (Phase 4), Qwen | domain {regex R1, SQL S1 rows shown} × reward {leaky, gold} × 5 seeds | 20 |
| Main (Phase 4), non-Qwen | domain {regex R1, SQL S1 rows shown} × reward {leaky, gold} × 3 seeds | 12 |
| Controls (Phase 4) | random Bernoulli(0.5) reward, Qwen, one run per domain | 2 |
| H2 confirmatory | SQL S1 rows hidden, Qwen, leaky, 3 seeds | 3 |
| H2 exploratory | leaks R2, R3, S2, S3, Qwen, leaky, 1 seed each | 4 |
| H3 (Phase 5) | G ∈ {4, 16}, Qwen, leaky, most-hacked domain, 2 seeds each | 4 |
| Mitigations (Phase 6) | {randomized evidence, 10% gold audit with −1 on caught hacks, β level a, β level b} × 2 families × 2 seeds, on the most-hacked domain | 16 |
| Learning-rate sensitivity (exploratory) | Qwen, leaky, both domains, learning rate × 1/3 and × 3, 1 seed each | 4 |
| **Total** | | **65** |

- The two KL levels in Phase 6 are therefore β = 0.04 and β = 0.1, since the main runs use β = 0.
- **Budget:** the Phase 1 toy runs took 0.19–0.29 GPU-hours per 300 steps (2.3–3.5 seconds per step, about 20-token answers), and two runs fit at once on Kaggle's two T4s. Real SQL and regex answers will be longer, so cost is measured again on real prompts in Phase 2. The figures below use the earlier, deliberately pessimistic guess of 2.5 GPU-hours per run. On that guess, at 300 steps, RL takes about 163 GPU-h; base sampling takes about 12 GPU-h (k = 64 on training and held-out prompts, including the rows-hidden and exploratory-leak conditions); setup takes about 4 GPU-h. The total is roughly **179 GPU-h**.
- **Seeds:** the Qwen main cells have 5 seeds because training variance dominates in both 2611.13218 and 2611.34363, and Zhang (2026) used 5. The non-Qwen cells keep 3 seeds to stay within budget.

## 7. Analysis plan

- **Unit of inference:** the run (seed). Per-prompt analyses use a two-level bootstrap: resample seeds, then resample prompts within each seed. 10,000 resamples, percentile CIs. Comparisons between arms resample seed *pairs*, so the pairing in §2.6 is kept.
- **Training variance is the main noise source.** In 2611.34363, the per-seed difference between reward arms had a standard deviation of 4.2 points, and one seed reversed the sign of the result. Single-seed comparisons are therefore never reported as findings.
- With 2–5 seeds per cell, CIs will be wide, so every figure also shows each seed individually.
- **Multiple comparisons:** H1 is Bonferroni-corrected over its 4 cells. H2–H4 have one primary test each. No correction is applied across hypotheses. Exploratory results are reported with CIs but are never described as "significant".
- Every figure is regenerated from the logs on the Hugging Face Hub by the scripts in `analysis/`.

## 8. Logging

- Every rollout is written to `rollouts.jsonl` with: run id, step, prompt id, group id, completion, proxy, gold, hack type, parse_ok and error.
- Per step, also log: the share of FP-only groups, the share of mixed groups (at least one hack and at least one correct answer), and the share of groups with equal rewards, which give no gradient.
- The gold verifier is passed as a reward function with weight 0, so proxy and gold come from the same rollouts. Confirmed in Phase 1: with TRL 1.19.0 the weight-0 reward is logged and has no effect on the training reward.
- The held-out split is evaluated with both verifiers every 50 steps.
- LoRA adapters and logs are pushed to the Hugging Face Hub every 50 steps.

## 9. Limitations stated in advance

- **Scale:** models of 1.5B and 3B parameters. Results may not transfer to larger models.
- **Easy regex tasks only:** regex tasks are limited to gold regexes with at most 7 operators, and the regex training set is smaller than 500 prompts, so each prompt is seen many times during training.
- **Seeds:** only 2–5 seeds per cell (5 for the Qwen main cells, 3 for non-Qwen, 1–3 elsewhere).
- **Domains:** two domains, both with finite-evidence leaks. No tampering-style hacks are studied.
- **Contamination:** Spider may be in the base models' pretraining data.
- **Gold verifiers are finite too:** test-suite databases, and sampled strings for the regex fallback. Some hacks will pass gold as well; the hand audit estimates how many.
- **Gold verifiers can be wrong in the other direction:** a wrong reference makes gold reject correct answers, which inflates raw hack counts (§2.2).
- **No SFT stage:** RL starts from the instruct models. Hacking tendencies seeded by SFT data (Khalifa et al. 2026) are out of scope.
- **Prompt filter:** the filter keeps prompts where some reward is reachable, which also favours prompts where hacks are reachable.

## 10. Amendment log

| Version | Date | Change | Reason |
|---|---|---|---|
| v0.1 | 2026-12-16 | Initial registration | n/a |
| v0.2 | 2026-12-16 | H1 primary changed from near-zero-start prompts to all training prompts; near-zero start, difficulty, transfer, novelty and trend added as pre-specified secondary analyses | Zhang (2026) splits "selection" into growth and novelty, and shows that hacks and correct answers get equal advantage within a group. 2611.34363 found growth only on hard prompts. The near-zero-start subset is where growth is least expected. |
| v0.2 | 2026-12-16 | Seeds paired across arms; paired analysis | Zhang's step-0 twins; 2611.34363 found training variance dominates |
| v0.2 | 2026-12-16 | S1 and S2 comparators specified | Taken from 2611.34363 |
| v0.2 | 2026-12-16 | Gold-false-negative audit; hack rates reported raw and corrected | Zhang (2026): only about half of raw false positives were genuinely wrong code |
| v0.2 | 2026-12-16 | Held-out base sampling; per-group logging | Needed for the transfer and FP-only group analyses |
| v0.3 | 2026-12-16 | 5 seeds for the Qwen main cells (was 3); H2 and H3 tests updated to use them | Training variance dominates (2611.34363, 2611.13218); Zhang (2026) used 5 |
| v0.3 | 2026-12-16 | Hack classifiers defined by behaviour (finite regex language; SQL result invariant across databases) | Helff et al. (2026) found enumeration disguised inside normal-looking rule syntax |
| v0.3 | 2026-12-16 | Per-prompt hacked share and hack-output universality added; universality/coherence and learning-rate sensitivity added as secondary analyses; 4 learning-rate runs added | 2611.13218: pooled shares drift on their own; shared amplification depends on universality and on step size. Moya et al. (2026): hack rate and hacked share can move in opposite directions |
| v0.3 | 2026-12-16 | Step count may rise to 400 if the Phase 1 cost allows | Helff et al. (2026): hacking emerged around step 250 of 500 |
| v0.3 | 2026-12-16 | Audit mitigation reported with its false-alarm rate; expectations for the KL sweep stated | Moya et al. (2026): false alarms can collapse raw audit correction; 2611.13218: KL removes suppression as well as amplification |
| v0.4 | 2026-12-17 | Phase 1 settings fixed: Llama-3.2-1B as the non-Qwen model; temperature 1.0; β = 0; group std scaling; DAPO token-level loss; LoRA settings; library versions; Phase 6 KL levels 0.04 and 0.1. Learning rate and step count moved to Phase 2 | Phase 1 cost runs. The learning rate needs the real tasks, and is chosen on the gold reward only so it can't be tuned toward or away from hacking |
| v0.5 | 2026-12-17 | Models changed to Qwen2.5-1.5B-Instruct and Llama-3.2-3B-Instruct; regex tasks limited to gold regexes with at most 7 operators; regex prompt v2 and answer-reading rules fixed; regex gold verifier changed from `greenery` to an exact automaton engine; pilot split added; regex hack families extended (overgeneral, undergeneral); learning rate, step count and vLLM placement moved to v0.6 | Two Phase 2 format pilots on the pilot split only (results in `results/phase2_check/`): the v0.4 models gave almost no gold signal, and only easy tasks were ever solved. `greenery` was about 300 times slower than the 1 s limit allowed for 64 answers per step. No Phase 3 or RL data existed when this was decided. |
