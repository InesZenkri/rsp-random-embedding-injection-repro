# Reproducing Random Suffix Prompting (RSP): Qwen2.5-Math-1.5B on MATH-500 and GSM8K

Reproduction attempt for the NeurIPS 2026 MLIntern reproducibility challenge.

Status: partial reproduction. In the configurations tested here (1.5B base model, suffix RSP), the suffix results show gains over baseline on both MATH-500 and GSM8K, consistent with the paper's claim. This is not a reproduction of the whole paper's main claim (more seeds, the 7B model and a full bf16 run are still open, see "Not done").
Paper: arXiv 2605.11936 ("random embedding injection" / RSP). Original code: https://github.com/heejunkim00/RSP

## What was reproduced

The paper's claim for the 1.5B base model with a ChatML prompt it was not trained on: appending a random suffix of 20 embeddings (RSP, L=20) raises greedy MATH-500 accuracy from 34.40 to 51.00 (Table 10, single seed).

This run uses the repo's own `eval.py` and config `qwen25_math_1.5b_base_chatml`: Qwen2.5-Math-1.5B base, greedy decoding, batch size 32, max 3072 new tokens, suffix length 20, embedding seed 15.

## Results (full MATH-500, 500 problems)

| | this repro (fp16) | paper |
|---|---|---|
| baseline | 39.6% (198/500) | 34.40% |
| suffix RSP, L=20, seed 15 | 53.0% (265/500) | 51.00% |
| suffix RSP, L=20, seed 16 | 51.4% (257/500) | |
| suffix RSP, L=20, seed 17 | 52.8% (264/500) | |
| suffix mean over seeds 15 to 17 | 52.4% (sd 0.9) | 51.00% |
| gain (mean suffix minus baseline) | +12.8 pts | +16.6 pts |

The greedy baseline does not depend on the embedding seed, so it was run once. Seeds 16 and 17 were run in a second Kaggle commit (suffix only, same settings).

![baseline vs suffix](figures/math500_baseline_vs_suffix.png)

The effect reproduces in direction and in most of its size: RSP is +12.8 points here (mean of three seeds, range 51.4 to 53.0) against +16.6 in the paper. Both of our numbers are higher than the paper's (baseline by 5.2 points, suffix mean by 1.4), so our gain is smaller. We did not find the cause of the gap. Candidates are the dtype change below, library versions and different padding or batching.

Other observations from the per-problem files:

- The baseline hits the 3072-token limit on 132 of 500 problems. With the suffix it is 50 of 500. Mean generated length drops from 1528 to 870 tokens. Part of the gain is the model finishing its answer instead of rambling. ![truncated answers](figures/math500_truncated_answers.png)
- Suffix vs baseline, per problem: 107 problems fixed, 40 broken.
- By difficulty level the gain is largest on levels 1 and 3 to 4 and disappears at level 5 (35.8% baseline, 35.1% suffix). ![by level](figures/math500_by_level.png)

## Results (full GSM8K test set, 1319 problems)

Same setup as MATH-500 (repo `eval.py`, Qwen2.5-Math-1.5B base, ChatML, greedy, batch 32, max 3072 new tokens, L=20, fp16), run on the GSM8K test split. Baseline and suffix seed 15 ran in parallel, one per T4.

| | this repro (fp16) |
|---|---|
| baseline | 45.79% (604/1319) |
| suffix RSP, L=20, seed 15 | 56.10% (740/1319) |
| gain | +10.3 pts |

![gsm8k baseline vs suffix](figures/gsm8k_baseline_vs_suffix.png)

The gain reproduces on GSM8K too, in the same direction as on MATH-500 (+10.3 points vs +12.8). Single seed (15) only, so no spread estimate here.

## Deviation from the paper setup: fp16 instead of bf16

The repo hardcodes bfloat16. A free Kaggle T4 has no native bf16 and runs it about 5x slower (a full run would not fit the session limits), so the main run patches `torch.bfloat16` to `torch.float16` in `model_utils.py`. Everything else is as in the repo config. **The main numbers above are fp16, not the paper's dtype.**

fp16 vs bf16 check, first 32 problems, same code, same batch (bf16 run on the T4):

| | fp16 | bf16 |
|---|---|---|
| baseline | 13/32 (40.6%) | 14/32 (43.8%) |
| suffix RSP | 23/32 (71.9%) | 19/32 (59.4%) |

Same right/wrong verdict on 27/32 (baseline) and 26/32 (suffix) problems; identical final answer on 24/32 and 20/32. The baseline agrees closely. The suffix run differs by 4 problems in fp16's favor. With 32 problems that is not enough to call the two dtypes equivalent or different, so **fp16 is not shown to be equivalent to bf16**. The baseline gain of RSP is positive in both dtypes (+27.5 and +15.6 points on these 32). A bf16 full run was not done.

![fp16 vs bf16](figures/first32_fp16_vs_bf16.png)

## Not done

- Only three seeds (15 to 17) on MATH-500; the paper reports seeds 15 to 19 elsewhere.
- GSM8K: one seed (15) only.
- 7B model not run (does not fit a T4).
- No full bf16 run.

## Setup and runtime

Kaggle notebooks, GPU T4 x2, internet on, unattended "Save & Run All" commits.
MATH-500: one T4 used, 5 h 59 min in total; runtimes baseline 9142 s, suffix 8902 s, bf16 check 1673 s + 1689 s.
GSM8K: both T4s (baseline on GPU0, suffix seed 15 on GPU1 in parallel), 6 h 10 min 40 s wall time; runtimes baseline 21904 s, suffix 22097 s.
Run it with `notebook.ipynb` (parameters in the first code cell). `DTYPE = "float16"` is the deviation; set `"bfloat16"` for the repo default.

## Files

- `notebook.ipynb`: the exact notebook that was run.
- `results/summary.json`: headline MATH-500 numbers.
- `results/gsm8k_summary.json`: headline GSM8K numbers.
- `results/*_per_problem.json`: per problem idx, level, ground truth, predicted answer, correct flag and generated token count (compact extract of the repo's output jsonl).
- `analyze.py`: rebuilds the figures and the fp16 vs bf16 comparison.
- `figures/`: the plots above.
