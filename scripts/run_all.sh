#!/bin/bash
# Re-run every HW3 experiment, then the tables, figures and report PDF.
# Run from this repository's root with the nanolm library (DeepDataMiningLearning commit 8418fc1) importable,
# i.e. its llm/ folder on PYTHONPATH, and the FineWeb validation shard prepared:
#   python -m nanolm.prepare --golf-shards 1 --dest data/golf
# Each benchmark config is split into one file per model (configs/hw3/split_*) only so that every piece fits
# a 2-hour job; running the full config (e.g. configs/hw3/B2_hw3.yaml) is equivalent. Finished benchmark
# jobs are skipped on re-run.
set -e
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
O=outputs/hw3          # results/runs/ in this repo is a copy of it, without LoRA adapters and lm_eval stdout logs

# Task 1: FineWeb bpb
for m in HuggingFaceTB/SmolLM2-135M HuggingFaceTB/SmolLM2-360M Qwen/Qwen2.5-0.5B Qwen/Qwen3-0.6B-Base; do
  python -m nanolm.finetune -c configs/part2/P1_eval_bpb.yaml model.name=$m name=bpb run_dir=$O/bpb/$(basename $m)
done
# Task 1: benchmarks (B2_laptop + Qwen3-0.6B-Base); Qwen models with batch 2 (RAM)
for f in configs/hw3/split_base/*.yaml; do python -m nanolm.benchmarks run -c $f; python scripts/bench_ok.py $f; done
# Task 1 follow-up: MMLU in cloze form
for f in configs/hw3/split_cloze/*.yaml; do python -m nanolm.benchmarks run -c $f; python scripts/bench_ok.py $f; done

# Task 2: scoring rule
mkdir -p $O/crosscheck
python -m nanolm.benchmarks crosscheck HuggingFaceTB/SmolLM2-360M --limit 300 | grep crosscheck | tee $O/crosscheck/ours_smollm2_360m.txt
python -m lm_eval --model hf --model_args pretrained=HuggingFaceTB/SmolLM2-360M,dtype=float32 --tasks arc_easy \
       --num_fewshot 0 --limit 300 --batch_size 8 --device cpu --log_samples --seed 1234 \
       --output_path $O/crosscheck/lmeval_smollm2_360m
python scripts/norm_flip.py $O/crosscheck/lmeval_smollm2_360m/HuggingFaceTB__SmolLM2-360M/samples_arc_easy_*.jsonl \
       HuggingFaceTB/SmolLM2-360M $O/crosscheck/norm_flip_smollm2_360m.json

# Task 3: SFT, LoRA rank x seed, then the alignment tax
for s in 1337 42; do for r in 4 16 64; do
  python -m nanolm.finetune -c configs/hw3/sft_lora_rank.yaml model.lora_r=$r model.lora_alpha=$((2*r)) seed=$s run_dir=$O/sft/r${r}_s$s
done; done
for f in configs/hw3/split_sft/*.yaml; do python -m nanolm.benchmarks run -c $f; python scripts/bench_ok.py $f; done

# Task 4: DPO, beta x seed (seed 42 without the mid-run evaluation, to fit the 2-hour job limit)
for b in 0.05 0.1 0.5; do
  python -m nanolm.finetune -c configs/hw3/dpo_beta.yaml train.dpo_beta=$b seed=1337 run_dir=$O/dpo/b${b}_s1337
  python -m nanolm.finetune -c configs/hw3/dpo_beta.yaml train.dpo_beta=$b seed=42 train.eval_every=0 run_dir=$O/dpo/b${b}_s42
done

# Task 5: architecture (config.json only)
python scripts/arch.py $O/arch

# Tables, figures, sample counts, report
python scripts/results_tables.py $O results
python scripts/make_figures.py $O figures
python scripts/sample_stats.py $O results/sample_stats.csv
node scripts/render_pdf.js report/report.html CMPE_258_HW3_Report.pdf
