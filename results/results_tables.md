## Table 1. Task 1: FineWeb bpb and benchmarks (accuracy % ± 1 SE, SE = sqrt(p(1-p)/n))

| model | params | FineWeb bpb | arc_easy (chance 25) | arc_challenge (chance 25) | hellaswag (chance 25) | mmlu (chance 25) | gsm8k (chance ~0) |
|---|---|---|---|---|---|---|---|
| SmolLM2-135M | 135M | 1.0098 | 55.3 ± 2.9 | 27.7 ± 2.6 | 43.7 ± 2.9 | 24.3 ± 0.4 | 2.0 ± 1.4 |
| SmolLM2-360M | 362M | 0.9279 | 66.3 ± 2.7 | 36.3 ± 2.8 | 55.3 ± 2.9 | 26.2 ± 0.4 | 5.0 ± 2.2 |
| Qwen2.5-0.5B | 494M | 0.9511 | 57.0 ± 2.9 | 32.7 ± 2.7 | 49.7 ± 2.9 | 49.5 ± 0.5 | 34.0 ± 4.7 |
| Qwen3-0.6B-Base | 596M | 0.9528 | 54.3 ± 2.9 | 37.0 ± 2.8 | 53.0 ± 2.9 | 52.6 ± 0.5 | 52.0 ± 5.0 |

Questions scored per task: arc_easy 300, arc_challenge 300, hellaswag 300, mmlu 10908, gsm8k 100

## Table 1b. MMLU letter form (default lm_eval `mmlu`, all questions up to 300/subject) vs. cloze form (`mmlu_continuation`, 50/subject), 0-shot

| model | letter form | cloze form |
|---|---|---|
| Qwen2.5-0.5B | 49.5 ± 0.5 | 31.5 ± 0.9 (n = 2850) |
| SmolLM2-135M | 24.3 ± 0.4 | 30.3 ± 0.9 (n = 2850) |
| SmolLM2-360M | 26.2 ± 0.4 | 33.6 ± 0.9 (n = 2850) |

## Table 2. Task 2: scoring rule on ARC-Easy, SmolLM2-360M, first 300 test questions

- ours: `[crosscheck] HuggingFaceTB/SmolLM2-360M (fp32) ARC-Easy test (n=300): acc 0.6833  acc_norm 0.6633  (159s, our 60-line scorer)`
- recomputed from lm_eval's logged log-likelihoods: acc 0.6833, acc_norm (chars, lm_eval rule) 0.6633, acc_norm (chars incl. leading space) 0.6867, acc_norm (tokens) 0.6233
- char -> token normalization changes 76 of 300 predictions: 23 wrong -> right, 35 right -> wrong, 18 wrong -> a different wrong answer

## Table 3. Task 3: SFT, held-out answer loss (nats/token), SmolLM2-135M, mean ± std over 2 seeds

Before SFT: 1.7969 (perplexity 6.03).

| LoRA rank | trainable params | after SFT | perplexity | Δ vs r=16 | paired p | train min |
|---|---|---|---|---|---|---|
| 4 | 1.22M (0.90%) | 1.6109 ± 0.00003 | 5.01 | +0.0162 | 0.032 | 53 |
| 16 | 4.88M (3.50%) | 1.5947 ± 0.00117 | 4.93 | +0.0000 |  | 47 |
| 64 | 19.54M (12.68%) | 1.5832 ± 0.00035 | 4.87 | -0.0115 | 0.059 | 54 |

## Table 4. Task 3: alignment tax, SmolLM2-135M before vs. after SFT (accuracy %, after = mean of 2 seeds; Δ in points)

| task | base ± SE | r=4 | r=16 | r=64 |
|---|---|---|---|---|
| arc_easy | 55.3 ± 2.9 | 54.7 (-0.7; seeds 55.0, 54.3) | 54.2 (-1.2; seeds 55.0, 53.3) | 52.7 (-2.7; seeds 53.3, 52.0) |
| arc_challenge | 27.7 ± 2.6 | 27.8 (+0.2; seeds 28.0, 27.7) | 27.3 (-0.3; seeds 27.3, 27.3) | 27.0 (-0.7; seeds 27.3, 26.7) |
| hellaswag | 43.7 ± 2.9 | 44.0 (+0.3; seeds 44.3, 43.7) | 45.2 (+1.5; seeds 45.0, 45.3) | 45.0 (+1.3; seeds 45.0, 45.0) |
| mmlu | 24.3 ± 0.4 | 26.1 (+1.8; seeds 26.2, 25.9) | 26.9 (+2.7; seeds 27.1, 26.8) | 27.3 (+3.0; seeds 27.3, 27.2) |
| gsm8k | 2.0 ± 1.4 | 2.5 (+0.5; seeds 2.0, 3.0) | 3.0 (+1.0; seeds 3.0, 3.0) | 2.0 (+0.0; seeds 1.0, 3.0) |

## Table 5. Task 4: DPO on Qwen2.5-0.5B-Instruct, 100 held-out UltraFeedback pairs (mean ± std over seeds)

Before DPO: reward accuracy 0.50 (all ties), margin 0, policy prefers chosen 0.61.

| β | seeds | reward accuracy | reward margin β·Δlogratio | Δlogratio (margin/β) | policy prefers chosen | train min |
|---|---|---|---|---|---|---|
| 0.05 | 2 | 0.660 ± 0.000 | 0.501 ± 0.034 | 10.029 ± 0.685 | 0.665 ± 0.007 | 75 |
| 0.1 | 2 | 0.690 ± 0.014 | 0.692 ± 0.076 | 6.917 ± 0.762 | 0.645 ± 0.021 | 79 |
| 0.5 | 2 | 0.695 ± 0.035 | 1.436 ± 0.238 | 2.872 ± 0.476 | 0.605 ± 0.007 | 78 |

## Table 6. Task 5: parameters per component (millions, % of the language model) and cache size

| model | layers (linear/full) | KV heads × dim | embedding | full attention | linear attention (Gated DeltaNet) | MLP | norms | total | KV/token | cache @32k | cache @262k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-2B | 24 (18/6) | 2 × 256 | 508.6 (27%) | 88.1 (5%) | 379.1 (20%) | 906.0 (48%) | 0.1 (0%) | 1882M | 12 KiB | 0.42 GB | 3.24 GB |
| Qwen3-1.7B | 28 (0/28) | 8 × 128 | 311.2 (18%) | 352.3 (20%) | — | 1057.0 (61%) | 0.1 (0%) | 1721M | 112 KiB | 3.76 GB | 30.06 GB |
| Qwen3.5-0.8B | 24 (18/6) | 2 × 256 | 254.3 (34%) | 44.0 (6%) | 189.8 (25%) | 264.2 (35%) | 0.1 (0%) | 752M | 12 KiB | 0.42 GB | 3.24 GB |
| Qwen3-0.6B | 28 (0/28) | 8 × 128 | 155.6 (26%) | 176.2 (30%) | — | 264.2 (44%) | 0.1 (0%) | 596M | 112 KiB | 3.76 GB | 30.06 GB |
