# Standalone SLM Reasoning Optimization and Ablation Plan

This document specifies an **independent** inference-time optimizer for small language models (SLMs). It lives entirely under `DEER/proposed_method/` and is **not** wired into `DEER/rq3_calibration_only/`. Shared grading and parsing helpers in `DEER/utils/` and `DEER/eda/` may be imported read-only.

## 1. Problem

Vanilla long-chain-of-thought generation on SLMs (baseline: `DEER/eda/check_token_gen/watch_gen.py`) often wastes tokens after the model has already stalled. Four independent failure modes appear in traces:

1. **Verbatim loops** — the model repeats 1–2 paragraphs almost word-for-word.
2. **Paraphrase rumination** — wording changes but no new numbers, equations, or facts appear.
3. **Trial-answer stagnation (oscillation & repetition)** — trial answers either oscillate between prior answers (e.g. `5 → 6 → 5 → 6`) or repeatedly lock onto the same answer (e.g. `5 → 6 → 6 → 6`) even when new digits appear in the rationale.
4. **Low-confidence drift** — new tokens keep arriving while probe confidence is flat or falling.

The controller accumulates a **stagnation budget** $W_k$ and stops thinking when the budget (or a method-specific hard stop) is hit, then emits a final answer (with optional 2-stage Answer Forcing).

> $W_k$ = how many “wasted” thinking tokens have been charged so far after chunk $k$.

## 2. Unified update (used by `full` and LOO modes)

After thinking chunk $k$ of length $\Delta t_k$ tokens (how many new tokens that chunk used):

$$
W_k = W_{k-1} + w_k \cdot \Delta t_k
$$

$$
w_k = \max_{i \in A} \bigl( w_k^{(i)} \bigr) \in [0, 1]
$$

| Symbol | Meaning |
| --- | --- |
| $W_k$ | cumulative stagnation budget after chunk $k$ |
| $W_{k-1}$ | budget from the previous chunk (start at $0$) |
| $\Delta t_k$ | token length of the new thinking chunk |
| $w_k$ | how “stalled” this chunk is, from $0$ (useful) to $1$ (fully stalled) |
| $w_k^{(i)}$ | stall score from detector $i$ (M1, M2, M3, or M4) |
| $A$ | set of **active** detectors for this run mode |

Standalone modes keep only one detector in $A$, so each method can be scored independently. Combined modes take the **maximum** stall score among the active detectors, then add that fraction of the chunk’s tokens to $W_k$.

## 3. Detectors (M1–M5)

### 3.1 M1 — Verbatim loop (`compute_verbatim_loop_weight`)

- Build consecutive $n$-grams with $n = 15$ over whitespace tokens of the new chunk $C_k$ and the earlier history $C_{<k}$.
- Let $G_k$ be the set of 15-grams in the new chunk, and $G_{<k}$ those already seen.

$$
r = \frac{|G_k \cap G_{<k}|}{|G_k|}
$$

If $G_k$ is empty, set $r = 0$.

- If $r \ge 0.60$, then $w_k^{(1)} = 1.0$, else $w_k^{(1)} = 0.0$.
- **Hard stop:** two consecutive loop hits (`loop_cycles_stop = 2`) → close `</think>` and answer (with 2-stage AF).
- After `max_judge_steps`, generation continues in **fixed 512-token blocks** so loops remain visible (the original DEER blind spot when `"Wait"` stops being checked).

> In words: if at least 60% of the new 15-grams already appeared in earlier thinking, charge the whole chunk as stalled.

Zero extra model forward pass.

### 3.2 M2 — Arithmetic entity novelty (`extract_math_entities`, `compute_novelty_weight`)

- Regex entities $E_k$: integers, decimals, LaTeX/ASCII fractions, equations of the form `a ± b = c`.
- Novelty = share of entities in this chunk that were **not** seen before:

$$
\nu_k = \frac{|E_k \setminus E_{<k}|}{|E_k|}
$$

| Symbol | Meaning |
| --- | --- |
| $E_k$ | math entities extracted from chunk $k$ |
| $E_{<k}$ | union of entities from all previous chunks |
| $\nu_k$ | fraction of **new** entities (1 = all new, 0 = nothing new) |

- If $E_k$ is empty (theory / GPQA-style), fall back to **word 3-gram** novelty with the same ratio.
- If $\nu_k = 0$, then $w_k^{(2)} = 1.0$, else $w_k^{(2)} = 0.0$.
- **Standalone stop** when the M2 budget crosses the calibrated reference:

$$
W_k^{(2)} \ge W_{\mathrm{ref}}^{(2)}
\quad\text{with}\quad
W_{\mathrm{ref}}^{(2)} = \max\bigl(300,\; P_{90}(W_{\mathrm{correct}}^{(2)})\bigr)
$$

$P_{90}(W_{\mathrm{correct}}^{(2)})$ is the 90th percentile of $W^{(2)}$ on **correct** calibration samples (or a sensitivity grid `{300, 512, 768, 1024}`).

Zero extra model forward pass. No embedding model.

### 3.3 M3 — Trial-Answer Stagnation: Oscillation and Repetition (`normalize_trial_answer`, `compute_oscillation_weight`)

- At each chunk boundary, greedy probe (`max_tokens=20`, stop at boxed close) after the suffix `\n**Final Answer**\n\boxed`.
- Canonicalize the trial answer $\hat{a}_k$ via `utils/parser.extract_answer` plus numeric/LaTeX normalization so `6.0`, `\frac{12}{2}`, and `6` match.
- Stagnation hit (unified for both **oscillation** and **repetition**) if the current trial answer already appeared in any previous step (requires $k \ge 2$):

$$
\hat{a}_k \in \{\hat{a}_1, \hat{a}_2, \dots, \hat{a}_{k-1}\}
$$

Then $w_k^{(3)} = 0.8$ (and increment `oscillation_hits`). Otherwise $w_k^{(3)} = 0$.

- **Standalone stop:** `oscillation_hits >= 2` **or** $W_k^{(3)} \ge W_{\mathrm{ref}}^{(3)}$.

> Examples (with default `oscillation_hits_stop = 2`):
> - **Oscillation (ping-pong):** `5 → 6 → 5 → 6` hits at step 3 (`5 ∈ {5, 6}`) and step 4 (`6 ∈ {5, 6, 5}`) → **stop at step 4**.
> - **Repetition (lock-in):** `5 → 6 → 6 → 6` hits at step 3 (`6 ∈ {5, 6}`) and step 4 (`6 ∈ {5, 6, 6}`) → **stop at step 4**; `6 → 6 → 6` hits at steps 2 and 3 → **stop at step 3**.
> - **Progress (no hit):** `5 → 6 → 7 → 8` never triggers.

Requires a short probe (no logprobs required).

### 3.4 M4 — Low-confidence drift and conformal corridor

Bottom-penalized probe confidence (from `logprobs=1`, skip the first token if it is `{`). Let $p$ be the list of remaining token probabilities:

$$
c_k = 0.7 \cdot \operatorname{geomean}(p) + 0.3 \cdot \min(p)
$$

> Mix 70% geometric mean (overall) with 30% weakest token so one low-probability digit cannot hide.

Drift weight — only charge when confidence did **not** go up:

$$
\Delta c_k = c_k - c_{k-1}
$$

- If $\Delta c_k \le 0$: $w_k^{(4)} = 0.5 \cdot (1 - c_k)$
- Otherwise: $w_k^{(4)} = 0$

Corridor (CRC, calibrated **off the test split**):

- **Accept** (`high_prob`) if $c_k \ge \hat{\lambda}_{+}$.
- **Fold** (`stagnation_fold`) if $k \ge 2$ and

$$
c_k \le \hat{\lambda}_{\mathrm{low}} \cdot \min\left(1,\; \frac{W_k^{(4)}}{W_{\mathrm{ref}}^{(4)}} \cdot \psi_k\right)
$$

where $\psi_k = 1 + \beta (1 - c_k)$ when confidence did not increase, else $\psi_k = 1$.

- **Safety gap:** $\hat{\lambda}_{\mathrm{low}} \le \hat{\lambda}_{+} - 0.20$.

Reference budget (same idea as M2):

$$
W_{\mathrm{ref}} = \max\bigl(300,\; P_{90}(W_{\mathrm{correct}})\bigr)
$$

Length ratio $t_k / T_{\mathrm{ref}}$ is **not** used; the controller uses the stagnation ratio $W_k / W_{\mathrm{ref}}$ instead.

Requires probe + logprobs. Calibration code is local (`calibration.py`); it does not import `rq3_calibration_only`.

### 3.5 M5 — Token-Effort vs. Confidence Divergence / TECD (`compute_tecd_information_value`, `compute_think_volatility`, `update_tecd_divergence`, `decide_tecd_exit`)

Online, **training-free and calibration-free** early-stopping monitor (no CRC calibration and no upper confidence threshold — easy problems terminate naturally via `</think>`).

- **Token Effort:** instantaneous effort $\Delta t_k$ (tokens generated in chunk $k$) and cumulative effort $T_k = \sum_{j=1}^{k} \Delta t_j$.
- **Information Value ($V_k \in [0, 1]$):** from greedy trial probing (`prob_check_gen`, `logprobs=1`, skipping opening `{`) with $m$ answer tokens having probabilities $p_{k,1}, \dots, p_{k,m}$ and logprobs $\ell_{k,j} = \log p_{k,j}$:

$$
c_k = (1 - \alpha)\left(\prod_{j=1}^{m} p_{k,j}\right)^{1/m} + \alpha \min_{1 \le j \le m} p_{k,j}
\qquad (\alpha = 0.30)
$$

$$
\sigma_{\mathrm{trial}, k} = \sqrt{\frac{1}{m}\sum_{j=1}^{m}\left(\ell_{k,j} - \bar{\ell}_k\right)^2},
\qquad
V_k = c_k \cdot \exp\bigl(-\gamma\,\sigma_{\mathrm{trial}, k}\bigr)
\qquad (\gamma = 1.0)
$$

- **Thinking-chunk volatility ($\sigma_{\mathrm{think}, k}$):** population std of logprobs over all $\Delta t_k$ thinking tokens in chunk $k$ (`logprobs=1` enabled on `think` chunks for `m5`; returns `None` when `< 2` tokens to avoid false triggers on empty/1-token chunks).
- **Divergence & Stagnation Budget ($W_k$):**
  - Initialize at $k = 1$: $W_1 = 0$, $m_{\mathrm{stag}} = 0$.
  - For $k \ge 2$, compute $\Delta V_k = V_k - V_{k-1}$ and marginal efficiency $\eta_k = \Delta V_k / \Delta t_k$:
    - **Progress** ($\Delta V_k > \delta_{\min}$): reset $m_{\mathrm{stag}} = 0$ and keep $W_k = W_{k-1}$ ($w_k^{(5)} = 0.0$).
    - **Divergence / Stagnation** ($\Delta V_k \le \delta_{\min}$): $W_k = W_{k-1} + \Delta t_k$ and $m_{\mathrm{stag}} \leftarrow m_{\mathrm{stag}} + 1$ ($w_k^{(5)} = 1.0$).
- **Online Stopping Rules** (followed by clean 2-stage Answer Forcing via `go_answer`):
  - **Churning Stop** (`tecd_churning_exit`): $T_k \ge T_{\min} \;\land\; W_k \ge W_{\max} \;\land\; m_{\mathrm{stag}} \ge M$.
  - **Loop Collapse** (`tecd_loop_collapse_exit`): $\sigma_{\mathrm{think}, k} < \tau_{\mathrm{vol}} \;\land\; \sigma_{\mathrm{think}, k-1} < \tau_{\mathrm{vol}}$.
  - **Hard Budget Cap** (`tecd_budget_cap`, also sets `too_long=1`): $T_k \ge B_{\max}$.

| CLI Flag | Symbol | Default | Role |
| --- | --- | --- | --- |
| `--tecd_alpha` | $\alpha$ | `0.30` | Weakest-token penalty weight in $c_k$ |
| `--tecd_gamma` | $\gamma$ | `1.0` | Trial-volatility discount in $V_k$ |
| `--tecd_delta_min` | $\delta_{\min}$ | `0.01` | Minimum $\Delta V_k$ to count as progress |
| `--tecd_t_min` | $T_{\min}$ | `512` | Minimum cumulative effort before Churning Stop |
| `--tecd_w_max` | $W_{\max}$ | `512.0` | Cumulative stagnant token budget threshold |
| `--tecd_m_stag` | $M$ | `3` | Consecutive stagnant steps required for Churning Stop |
| `--tecd_tau_vol` | $\tau_{\mathrm{vol}}$ | `0.08` | Thinking-logprob volatility floor for Loop Collapse |
| `--tecd_b_max` | $B_{\max}$ | `think_ratio * max_tokens` | Hard thinking-token cap |
| `--tecd_atp_cues` | — | `"Wait,Alternatively"` | Comma-separated ATP stop cues for `m5` |

Requires probe + logprobs on both `think` and `prob_check_gen`. Standalone mode `m5` only (`full` and `loo_no_*` remain M1–M4).

## 4. Hybrid chunking

Shared by every method except vanilla `M0` / `M0+AF`:

1. While `thinking_steps < max_judge_steps` (default 10): generate with stop `["Wait", "</think>", EOS]` (for `m5`, ATP cues come from `--tecd_atp_cues`, default `Wait,Alternatively`, and `think` requests `logprobs=1`).
2. After that: generate **up to 512 tokens** per chunk, stop only on `</think>` / EOS (loop detector still runs).
3. Thinking budget: `think_ratio * max_tokens` (default `0.9 * 16000`). Hitting the cap sets `too_long=1` and moves to the answer phase.
4. Answer phase: normal completion, then 2-stage AF if `\boxed{...}` is missing (`utils.exit_guards`).

## 5. Ablation matrix (independent evaluation)

Each row is a **separate run**. Methods are not stacked unless the mode name says so.

| Mode | Active detectors | Probe | Stop rule |
| --- | --- | --- | --- |
| `m0` | none | no | Vanilla single pass (`watch_gen.py` parity): `temperature=0`, `max_tokens=16000`, no AF |
| `m0_af` | none | no | Same as `m0` plus 2-stage AF if boxed is missing (format-recovery control) |
| `m1` | M1 | no | 2 consecutive 15-gram loops, else think cap |
| `m2` | M2 | no | Stop when $W^{(2)} \ge W_{\mathrm{ref}}^{(2)}$ |
| `m3` | M3 | yes | 2 oscillation hits **or** $W^{(3)} \ge W_{\mathrm{ref}}^{(3)}$ |
| `m4` | M4 | yes + logprobs | CRC corridor on $W^{(4)} / W_{\mathrm{ref}}$ |
| `m5` | M5 (TECD) | yes + think & probe logprobs | Calibration-free: Churning ($T_k \ge T_{\min} \land W_k \ge W_{\max} \land m_{\mathrm{stag}} \ge M$), Loop Collapse ($\sigma_{\mathrm{think}, k}, \sigma_{\mathrm{think}, k-1} < \tau_{\mathrm{vol}}$), or Hard Cap ($T_k \ge B_{\max}$) |
| `m1_m2` | M1, M2 | no | $w = \max(w^{(1)}, w^{(2)})$ + M1 hard stop + $W \ge W_{\mathrm{ref}}$ |
| `m3_m4` | M3, M4 | yes + logprobs | $w = \max(w^{(3)}, w^{(4)})$ + M3 hits + CRC |
| `full` | M1–M4 | yes + logprobs | $w = \max_i w^{(i)}$, M1 hard stop, CRC on $W / W_{\mathrm{ref}}$ |
| `loo_no_m1` | M2–M4 | yes | `full` without M1 |
| `loo_no_m2` | M1, M3, M4 | yes | `full` without M2 |
| `loo_no_m3` | M1, M2, M4 | yes | `full` without M3 |
| `loo_no_m4` | M1–M3 | yes | `full` without M4 (no CRC; stop on $W \ge W_{\mathrm{ref}}$ + M1/M3 hard stops) |

`M0` is the **primary baseline**. `M0+AF` isolates Answer Forcing from stagnation detectors. LOO rows measure **marginal** contribution of each detector inside the union.

## 6. Metrics (`evaluate.py`)

Paired on the same `(model, dataset, split, seed, index)` as `M0`.

### Axis 1 — Accuracy

- `strict_acc`: Pass@1 on last `\boxed{...}` (`eda/analyze_res.py` + `utils/grader.py`).
- `delta_acc_vs_m0`, `delta_acc_vs_m0_af` (percentage points).
- `boxed_rate`, `af_recovery_acc`.
- Optional LLM-judge accuracy for unboxed tails.

### Axis 2 — Tokens and compute

- Mean `thinking_tokens`, `answer_tokens`, `probe_tokens`, `total_tokens` (model tokenizer).
- `p50`, `p90`, `p95`, `p99` of total tokens.
- Token compression ratio (higher = fewer tokens than vanilla):

$$
\mathrm{CR} = 1 - \frac{\bar{T}_{\mathrm{method}}}{\bar{T}_{\mathrm{M0}}}
$$

- Probe overhead:

$$
\mathrm{probe\_overhead} = \frac{\bar{T}_{\mathrm{probe}}}{\bar{T}_{\mathrm{total}}}
$$

$\bar{T}$ means the average token count over the evaluation set.

- `ceiling_hit_rate`, `sec_per_question`.

### Axis 3 — Safety (paired flips)

Let $y$ be the gold answer, $\hat{y}_{\mathrm{m}}$ the method prediction, $\hat{y}_{\mathrm{M0}}$ the vanilla prediction.

- **Regret** (right → wrong): among questions M0 already got right, how often the method is wrong:

$$
\mathrm{Regret} = P(\hat{y}_{\mathrm{m}} \neq y \mid \hat{y}_{\mathrm{M0}} = y)
$$

- **Rescue** (wrong → right): among questions M0 got wrong, how often the method is right:

$$
\mathrm{Rescue} = P(\hat{y}_{\mathrm{m}} = y \mid \hat{y}_{\mathrm{M0}} \neq y)
$$

- McNemar p-value on the 2×2 correctness table.

### Axis 4 — Diagnostics

- Exit mix: `regular_end`, `verbatim_loop_exit`, `novelty_exit`, `oscillation_exit`, `high_prob`, `stagnation_fold`, `tecd_churning_exit`, `tecd_loop_collapse_exit`, `tecd_budget_cap`, `too_long`, with accuracy **conditional on exit**.
- **Trigger precision:** among early stops, fraction where `M0` was wrong, hit the ceiling, or used at least $2\times$ as many tokens for the same graded answer.
- **Acc per 1k tokens:** `strict_acc / (avg_total_tokens / 1000)`.
- Pareto: CR is useful if accuracy does not drop more than 1 percentage point:

$$
\Delta\mathrm{Acc} \ge -1.0\ \text{pp}
$$

## 7. Data, models, metadata

CLI selects **any local SLM path** and **any dataset folder** under `DEER/data/` (`gsm8k`, `math`, `aime`, `aime25`, `amc`, `gpqa`, `olympiadbench`, …). Splits: `test` from `DEER/data/<ds>/test.jsonl`; calibration **must not** use `test` (use `--split train` or a jsonl that is not the eval set).

Every run writes:

```
proposed_method/outputs/<model_name>/<dataset>/<mode>/<run_id>/
  metadata.json      # full config (model, dataset, split, seed, mode, chunking, generation, detectors, calibration)
  results.jsonl
  eval_summary.json  # written by evaluate.py
```

`metadata.json` always records the chosen model path, dataset path, split, seed, `num_samples`, mode, and hashed `run_id` so ablations remain comparable.

**Leakage:** `calibration.py` refuses `split=test`.

Suggested protocol:

1. Calibrate on ~250 GSM8K train traces (`--record_traces 1`, `--mode full` or `m4`).
2. Evaluate GSM8K test (in-domain) and MATH / GPQA (OOD; GPQA stresses M2’s 3-gram fallback).
3. Repeat the matrix on each available local SLM (`Qwen3-0.6B`, `Qwen3-1.7B`, `Qwen3-4B`, `DeepSeek-R1-Distill-Qwen-1.5B`, …).

## 8. Layout

| Path | Role |
| --- | --- |
| `proposed_method/plan/plan.md` | This spec |
| `proposed_method/detectors.py` | M1–M5 pure functions |
| `proposed_method/calibration.py` | $W_{\mathrm{ref}}$ + CRC grid search |
| `proposed_method/run_io.py` | jsonl, metadata, checkpoints, mode map |
| `proposed_method/run_baseline.py` | `m0` / `m0_af` |
| `proposed_method/run_method.py` | hybrid chunking + all other modes |
| `proposed_method/evaluate.py` | 4-axis paired report |
| `proposed_method/tests/` | Unit tests (no GPU) |

## 9. CLI (from `DEER/`)

```bash
# Vanilla baseline (watch_gen parity, batched)
python proposed_method/run_baseline.py --mode m0 --model_name_or_path ./Qwen3-1.7B --dataset gsm8k --split test

# Format-recovery control
python proposed_method/run_baseline.py --mode m0_af --model_name_or_path ./Qwen3-1.7B --dataset gsm8k --split test

# Independent methods
python proposed_method/run_method.py --mode m1 --model_name_or_path ./Qwen3-1.7B --dataset gsm8k --split test
python proposed_method/run_method.py --mode m2 --w_ref 512 --dataset gsm8k
python proposed_method/run_method.py --mode m3 --dataset gsm8k
python proposed_method/run_method.py --mode m4 --conformal_config proposed_method/outputs/.../conformal_params.json
python proposed_method/run_method.py --mode m5 --model_name_or_path ./Qwen3-1.7B --dataset gsm8k --split test

# Union and LOO
python proposed_method/run_method.py --mode full --conformal_config ...
python proposed_method/run_method.py --mode loo_no_m1 --conformal_config ...

# Calibrate (CPU) from train traces
python proposed_method/run_method.py --mode full --split train --num_samples 250 --record_traces 1 --dataset gsm8k
python proposed_method/calibration.py --trace_path <run>/results.jsonl --output_config <run>/conformal_params.json --dataset gsm8k

# Paired eval
python proposed_method/evaluate.py --method_results <method>/results.jsonl --baseline_results <m0>/results.jsonl --tokenizer ./Qwen3-1.7B --dataset gsm8k
```

## 10. How to read an ablation

A method is **useful** if, versus `M0` on the same indexes:

1. `delta_acc_vs_m0` is at least $-1$ percentage point (or McNemar is not significantly worse), **and**
2. `token_compression_ratio` is clearly positive (especially `p95` / `p99`), **and**
3. regret is small relative to rescue.

LOO: if `full` minus detector $M_i$ loses most of the compression or increases regret, $M_i$ is doing real work. If `m1_m2` matches `full` on compression with lower `probe_overhead_ratio`, zero-probe detectors are enough for that SLM.
