# CMPE 258 HW3: Working with modern LLMs (Part 3)

Report: `CMPE_258_HW3_Report.pdf`. Everything else in this repo supports it. No checkpoints, LoRA adapters or datasets are included.

| Folder | Contents |
|---|---|
| `configs/` | Every config used. `part2/` and `part3/` are the unchanged tutorial configs; my own files are in `configs/hw3/` |
| `configs/hw3/` | `sft_lora_rank.yaml` (task 3), `dpo_beta.yaml` (task 4), `B2_hw3.yaml` (task 1 benchmarks), `B2_sft_tax.yaml` (alignment tax), `B2_mmlu_cloze.yaml` (MMLU cloze follow-up). `split_*/` hold the same configs split per model, as they were actually run |
| `results/results_tables.md` | Every table in the report, generated from the run records |
| `results/task*/` | `summary.csv` / `summary.md` per task (seed statistics and paired tests from `nanolm.analyze`), benchmark tables with standard errors |
| `results/sample_stats.csv` | Counts over the before/after samples (template echoes, repeated lines, "Certainly!", markdown bold, pinyin given) |
| `results/runs/` | Each run's `metrics.json`, `meta.json`, `config.yaml`, train/eval logs and `samples_before/after.txt`; lm_eval `results_*.json`; the crosscheck samples; `arch.json`; `published_numbers.json` (paths shortened) |
| `figures/` | All figures in the report |
| `report/report.html` | Source of the report PDF |
| `scripts/` | `run_all.sh` (re-runs everything), `results_tables.py`, `make_figures.py`, `norm_flip.py` (task 2), `arch.py` (task 5), `sample_stats.py`, `bench_ok.py`, `split_bench.py`, `render_pdf.js` |

## Experiments

| Task | Config | Runs | What it does |
|---|---|---:|---|
| 1. Evaluate small models | `part2/P1_eval_bpb.yaml`, `hw3/B2_hw3.yaml` | 4 bpb + 4 benchmark suites | SmolLM2-135M, SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B-Base: FineWeb bpb; ARC-Easy, ARC-Challenge, HellaSwag (300 each), MMLU (10,908), GSM8K (100, 5-shot) |
| 1. Follow-up | `hw3/B2_mmlu_cloze.yaml` | 3 | MMLU scored on the answer text (cloze) instead of the letter, 50 per subject |
| 2. Scoring rule | `nanolm.benchmarks crosscheck` + `lm_eval` | 2 | ARC-Easy, first 300 questions, SmolLM2-360M; char vs. token normalization re-scored from lm_eval's logged log-likelihoods |
| 3. SFT | `hw3/sft_lora_rank.yaml`, `hw3/B2_sft_tax.yaml` | 6 + 6 | LoRA rank 4 / 16 / 64 × seeds 1337, 42 on SmolLM2-135M (Alpaca, 2,000 examples); benchmarks of every adapter |
| 4. DPO | `hw3/dpo_beta.yaml` | 6 | β = 0.05 / 0.1 / 0.5 × seeds 1337, 42 on Qwen2.5-0.5B-Instruct (UltraFeedback, 800 pairs) |
| 5. Architecture | `scripts/arch.py` | — | Parameters per component and KV cache of Qwen3.5-2B vs. Qwen3-1.7B (and 0.8B vs. 0.6B), from `config.json` only |

## Reproducibility facts

```
nanolm (DeepDataMiningLearning) commit: 8418fc1bae85657190f11749483bf2e729b9702c  (dirty=False; no library code changed)
device: cpu, 4 cores, 15 GB RAM, no GPU (fp32, compile=no) | torch 2.15.0 | transformers 5.25.0 | peft 0.22.0 | lm_eval 0.4.13 | Python 3.13
task                         jobs   wall-clock min
1. bpb                          4       ~19
1. benchmarks (4 models)        4      ~371
1. MMLU cloze (3 models)        3       ~84
2. crosscheck + lm_eval         2        ~3
3. SFT (6 runs)                 6      ~324
3. alignment-tax benchmarks     6      ~193
4. DPO (6 runs)                 6      ~569
TOTAL                                 ~26.0 h
```

Two departures from the tutorial's reference settings, both forced by the CPU: SFT used SmolLM2-135M (the tutorial's 8 GB-laptop option; the 360M model took 2.6 h per run), and DPO used micro-batches of 1 pair with 8 accumulation steps instead of 2 × 4 (identical loss; 2 × 4 ran out of RAM).

## Reproduce

With the `nanolm` library at the commit above importable (its `llm/` folder on `PYTHONPATH`), run from this folder:

```bash
pip install -r requirements.txt
```

```bash
python -m nanolm.prepare --golf-shards 1 --dest data/golf
```

```bash
bash scripts/run_all.sh
```

To rebuild only the tables, figures and PDF from the included run records:

```bash
python scripts/results_tables.py results/runs results
python scripts/make_figures.py results/runs figures
node scripts/render_pdf.js report/report.html CMPE_258_HW3_Report.pdf
```
